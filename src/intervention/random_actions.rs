//! Random actions for tests that compare several passes with one stateless pass.
//!
//! A test draws a list of [`RandomAction`]s, registers it twice, once for one pass
//! over a whole text and once for a sequence of passes over it, and compares what
//! the [`Reader`]s return. The changes keep small integers small multiples of
//! 1/4, so a toy model that computes with them stays exact.

use burn::tensor::{Tensor, TensorData, backend::Backend};
use proptest::{prelude::*, sample::Index};

use super::{Axis, Hooks, Point, PointInfo, Selection};

/// Largest rank of an activation point.
const MAX_RANK: usize = 5;

/// One action at a random point and selection, with a capture of what it leaves there.
#[derive(Clone, Debug)]
pub(crate) struct RandomAction {
    /// Picks a point of the catalog.
    point: Index,
    /// Start, length, and whether the end stays open, for every selected axis.
    ranges: Vec<Option<(Index, Index, bool)>>,
    /// What happens to the selection.
    change: Change,
    /// Whether it happens after all other actions at the point.
    settled: bool,
}

/// What a random action does to its selection `x`.
#[derive(Clone, Copy, Debug)]
enum Change {
    /// Leaves it alone.
    Keep,
    /// Continues with `1 + |x|`.
    ///
    /// An edited divisor of a normalization must not come near zero, or the normalization
    /// magnifies rounding without bound. No sequence of these changes brings a divisor
    /// there: this one gives at least one, and the others add or write zero or more.
    Enlarge,
    /// Adds a quarter of each token's column, as told by the callback's site.
    AddColumn,
    /// Continues with small numbers that differ between elements.
    Replace,
}

/// Reads what a selection held after its action, as shape and row-major values.
///
/// Attention scores have a meaning only where the pattern may be positive; the
/// scores of all other links read zero.
pub(crate) type Reader<B> = Box<dyn Fn(&Hooks<'_, B>) -> (Vec<usize>, Vec<f32>)>;

/// The text that actions select from.
pub(crate) struct Text<'t> {
    /// Every point with the shape it has in one pass over the whole text.
    pub(crate) points: &'t [(PointInfo, Vec<usize>)],
    /// Columns cached before the first hooked pass; no action selects their tokens.
    pub(crate) cached: usize,
}

/// Draws one to four actions.
pub(crate) fn random_actions() -> impl Strategy<Value = Vec<RandomAction>> {
    let range = prop::option::of((any::<Index>(), any::<Index>(), any::<bool>()));
    let ranges = prop::collection::vec(range, MAX_RANK);
    let changes = vec![
        Change::Keep,
        Change::Enlarge,
        Change::AddColumn,
        Change::Replace,
    ];
    let change = prop::sample::select(changes);
    let action = (any::<Index>(), ranges, change, any::<bool>());
    let action = action.prop_map(|(point, ranges, change, settled)| RandomAction {
        point,
        ranges,
        change,
        settled,
    });
    prop::collection::vec(action, 1..5)
}

impl RandomAction {
    /// Returns the point at which this action acts.
    pub(crate) fn point<'t>(&self, text: &Text<'t>) -> &'t PointInfo {
        &self.point.get(text.points).0
    }

    /// Registers the action, then a capture of its selection.
    ///
    /// In a sequence that continues a cache, an action without a token selection
    /// covers the columns that hooked passes compute. One pass over the `whole`
    /// text computes them all, so there the same columns are named explicitly. A
    /// replacement behind a cache must always name them.
    pub(crate) fn register<B: Backend>(
        &self,
        hooks: &mut Hooks<'_, B>,
        text: &Text<'_>,
        whole: bool,
    ) -> Reader<B> {
        match self.point(text).rank() {
            2 => self.typed::<B, 2>(hooks, text, whole),
            3 => self.typed::<B, 3>(hooks, text, whole),
            4 => self.typed::<B, 4>(hooks, text, whole),
            5 => self.typed::<B, 5>(hooks, text, whole),
            rank => panic!("no token point has rank {rank}"),
        }
    }

    /// Registers the action at a point of known rank.
    fn typed<B: Backend, const D: usize>(
        &self,
        hooks: &mut Hooks<'_, B>,
        text: &Text<'_>,
        whole: bool,
    ) -> Reader<B> {
        let (point, shape) = self.point.get(text.points);
        let tokens = point.axes.iter().position(Axis::follows_tokens);
        let tokens = tokens.expect("random actions act at token points");
        let names_tokens = matches!(self.change, Change::Replace) && text.cached > 0;
        let mut slices = Vec::new();
        let mut selected = [0; D];
        for (dimension, (&axis, &extent)) in point.axes.iter().zip(shape).enumerate() {
            let first = if dimension == tokens { text.cached } else { 0 };
            let (start, end) = match self.ranges[dimension] {
                Some((start, length, open)) => {
                    let start = first + start.index(extent - first);
                    let end = start + 1 + length.index(extent - start);
                    (start, (!open).then_some(end))
                }
                None if whole || dimension == tokens && names_tokens => (first, None),
                None => {
                    selected[dimension] = extent - first;
                    continue;
                }
            };
            selected[dimension] = end.unwrap_or(extent) - start;
            slices.push((axis, start, end));
        }
        // The same elements of this point, or of another one with the same axes.
        let select = |name: String| {
            let point = PointInfo {
                name,
                ..point.clone()
            };
            let selection = Selection::from(Point::<D>::try_from(point).unwrap());
            slices
                .iter()
                .fold(selection, |selection, &(axis, start, end)| match end {
                    Some(end) => selection.slice(axis, start..end),
                    None => selection.slice(axis, start..),
                })
        };
        let mut selection = select(point.name.clone());
        if self.settled {
            selection = selection.settled();
        }
        let derived = point.is_read_only();
        match self.change {
            Change::Keep => {}
            _ if derived => {}
            Change::Enlarge => hooks.edit(selection.clone(), |x| x.abs() + 1.0),
            Change::AddColumn => hooks.edit_at(selection.clone(), move |x, site| {
                let columns = site.columns.clone().map(|column| column as f32 * 0.25);
                let mut extents = [1; D];
                extents[tokens] = site.columns.len();
                x + small_numbers(columns, extents)
            }),
            Change::Replace => {
                let elements = 0..selected.iter().product::<usize>();
                let donor = elements.map(|element| (element * 7 % 9) as f32 * 0.25);
                hooks.replace(selection.clone(), small_numbers(donor, selected));
            }
        }
        let capture = hooks.capture(selection);
        let pattern = point.name.strip_suffix(".scores");
        let pattern = pattern.map(|prefix| hooks.capture(select(format!("{prefix}.pattern"))));
        Box::new(move |hooks| {
            let mut activation = hooks.get(&capture).unwrap();
            if let Some(pattern) = &pattern {
                let hidden = hooks.get(pattern).unwrap().lower_equal_elem(0.0);
                activation = activation.mask_fill(hidden, 0.0);
            }
            let shape = activation.dims().to_vec();
            (shape, activation.into_data().to_vec().unwrap())
        })
    }
}

/// Builds a tensor from host values on the default device.
fn small_numbers<B: Backend, const D: usize>(
    values: impl Iterator<Item = f32>,
    shape: [usize; D],
) -> Tensor<B, D> {
    let values = TensorData::new(values.collect::<Vec<_>>(), shape);
    Tensor::from_data(values, &Default::default())
}
