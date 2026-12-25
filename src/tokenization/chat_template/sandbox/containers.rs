//! Containers that the sandbox returns in place of MiniJinja's lazy views.
//!
//! Several MiniJinja builtins return a view: a slice keeps the whole list it
//! was taken from, `zip` keeps its operands, and `chain` keeps every map. What
//! a view keeps alive is neither printed nor iterated, yet it is dropped with
//! the view, by native recursion. A loop around `{% set x = x[1:] %}` stacks
//! one view on another until dropping the last one overflows the thread's
//! stack.
//!
//! The replacements here hold their items directly, so everything a value
//! keeps alive can be seen from outside, and the nesting check (see
//! `nesting`) measures all of it:
//!
//! - a slice or reversed list is a [`SliceView`], one list plus the indices it
//!   selects (verified arithmetic, see `slices`); a view of a view selects
//!   from the same list;
//! - `zip` builds its rows, and `chain` builds the merged map;
//! - `groupby` yields [`Group`]s that hold their items as a view.
//!
//! What a template can observe is unchanged, down to which results MiniJinja
//! calls an iterable rather than a sequence, with these exceptions:
//!
//! - a slice of a value that cannot tell its length can;
//! - a slice with a negative step of an empty list or string is empty, as in
//!   Python, where MiniJinja's arithmetic counts one item and panics;
//! - a reversed map lists its keys last to first, as in Jinja2, where
//!   MiniJinja leaves them in order;
//! - `zip` refuses every argument that is not iterable, where MiniJinja yields
//!   no rows if an earlier one has no length.

use std::{collections::BTreeMap, sync::Arc};

use minijinja::{
    Error, ErrorKind, Value, filters,
    value::{Enumerator, Kwargs, Object, ObjectRepr, ValueKind},
};

use super::{
    RenderBudget, collect_bounded, collect_items, limit_error,
    slices::{Selection, everything, position, reversed, select, select_unsized, within},
};

/// Some items of one list, which MiniJinja sees as an iterable of known length.
#[derive(Debug)]
pub(super) struct SliceView {
    /// The whole list.
    items: Arc<Vec<Value>>,
    /// The selected indices, all below the list's length.
    selection: Selection,
}

impl SliceView {
    /// A view of the `selection` of `items` as a template value.
    fn value(items: Arc<Vec<Value>>, selection: Selection) -> Value {
        Value::from_object(Self { items, selection })
    }

    /// The whole list, which the view keeps alive.
    pub(super) fn base(&self) -> &Arc<Vec<Value>> {
        &self.items
    }
}

impl Object for SliceView {
    /// Slices of lists are iterables, not sequences, in MiniJinja.
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Iterable
    }

    /// The selected items, in order.
    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let view = Arc::clone(self);
        Enumerator::Iter(Box::new((0..self.selection.count).map(move |k| {
            let index = position(view.selection, k);
            view.items.get(index).cloned().unwrap_or_default()
        })))
    }
}

/// An iterable over all of `items`.
fn iterable(items: Vec<Value>) -> Value {
    let selection = everything(items.len());
    SliceView::value(Arc::new(items), selection)
}

/// `value[start:stop:step]` for a sequence or iterable and a `step` that is not zero.
///
/// A slice of a list, or of a slice, is a view and costs nothing. The items it
/// selects from any other iterable are collected and charged.
pub(super) fn sliced(
    budget: &RenderBudget,
    value: &Value,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Result<Value, Error> {
    /// Operation name quoted by limit errors.
    const OPERATION: &str = "slice `[:]`";
    if let Some(items) = value.downcast_object::<Vec<Value>>() {
        let selection = select(items.len(), start, stop, step);
        return Ok(SliceView::value(items, selection));
    }
    if let Some(view) = value.downcast_object_ref::<SliceView>() {
        let selection = select(view.selection.count, start, stop, step);
        let selection = within(view.selection, selection);
        return Ok(SliceView::value(Arc::clone(&view.items), selection));
    }
    if step < 0 {
        // MiniJinja collects the items as well, to count them.
        let items = collect_items(budget, [value], OPERATION)?;
        let selection = select(items.len(), start, stop, step);
        return Ok(SliceView::value(Arc::new(items), selection));
    }
    let selection = match value.len() {
        Some(length) => select(length, start, stop, step),
        None => select_unsized(start, stop, step),
    };
    let chosen = value
        .try_iter()?
        .skip(selection.first)
        .step_by(selection.stride)
        .take(selection.count);
    collect_bounded(budget, chosen, OPERATION).map(iterable)
}

/// `text[start:stop:step]`, counted in characters, for a negative `step`.
///
/// MiniJinja selects the same characters, but panics for an empty text and, in
/// a build with overflow checks, for a start before the stop.
pub(super) fn sliced_text(text: &str, start: Option<i64>, stop: Option<i64>, step: i64) -> String {
    let length = text.chars().count();
    let selection = select(length, start, stop, step);
    text.chars()
        .rev()
        .skip(length.saturating_sub(selection.first + 1))
        .step_by(selection.stride)
        .take(selection.count)
        .collect()
}

/// `value|reverse` for a sequence, iterable, or map (whose keys it reverses).
///
/// A reversed list, or slice of one, is a view and costs nothing. Any other
/// container's items are collected and charged.
pub(super) fn reversed_items(budget: &RenderBudget, value: &Value) -> Result<Value, Error> {
    if let Some(view) = value.downcast_object_ref::<SliceView>() {
        let selection = within(view.selection, reversed(view.selection.count));
        return Ok(SliceView::value(Arc::clone(&view.items), selection));
    }
    let items = match value.downcast_object::<Vec<Value>>() {
        Some(items) => items,
        None => Arc::new(collect_items(budget, [value], "reverse")?),
    };
    let selection = reversed(items.len());
    Ok(SliceView::value(items, selection))
}

/// `operands[0]|zip(operands[1], ...)`: rows of one item each, up to the shortest operand.
///
/// Every row is charged as one item plus its own items.
pub(super) fn zipped(budget: &RenderBudget, operands: &[Value]) -> Result<Value, Error> {
    let mut columns = Vec::with_capacity(operands.len());
    for operand in operands {
        columns.push(operand.try_iter().map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!(
                    "zip filter argument must be iterable, got {}",
                    operand.kind()
                ),
            )
        })?);
    }
    let limit = budget.limits().sequence_items;
    let mut rows = Vec::new();
    while let Some(row) = columns
        .iter_mut()
        .map(Iterator::next)
        .collect::<Option<Vec<_>>>()
    {
        if rows.len() == limit {
            return Err(limit_error(format!(
                "zip would produce more than the {limit}-item limit for one sequence"
            )));
        }
        budget.reserve_items(row.len().saturating_add(1), "zip")?;
        rows.push(Value::from(row));
    }
    Ok(iterable(rows))
}

/// `maps[0]|chain(maps[1], ...)` for maps: one map, where the last defined value of a key wins.
///
/// Every entry of every map is charged.
pub(super) fn merged(budget: &RenderBudget, maps: &[Value]) -> Result<Value, Error> {
    let entries = maps
        .iter()
        .map(|map| map.len().unwrap_or(0))
        .fold(0, usize::saturating_add);
    budget.reserve_items(entries, "chain")?;
    let mut merged = BTreeMap::new();
    for map in maps {
        for key in map.try_iter()? {
            let item = map.get_item(&key)?;
            if item.is_undefined() {
                merged.entry(key).or_insert(item);
            } else {
                merged.insert(key, item);
            }
        }
    }
    Ok(Value::from(merged))
}

/// One group of `groupby`: the pair `(grouper, list)`, whose parts also have those names.
#[derive(Debug)]
struct Group {
    /// The value the items have in common.
    grouper: Value,
    /// The items, as an iterable.
    list: Value,
}

impl Object for Group {
    /// A group unpacks like a pair.
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    /// The parts by position or name.
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        match (key.as_usize(), key.as_str()) {
            (Some(0), None) | (None, Some("grouper")) => Some(self.grouper.clone()),
            (Some(1), None) | (None, Some("list")) => Some(self.list.clone()),
            _ => None,
        }
    }

    /// Two parts.
    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(2)
    }
}

/// MiniJinja's `groupby` with each of its lazy groups rebuilt as a [`Group`].
///
/// The caller has charged the result.
pub(super) fn grouped(
    value: Value,
    attribute: Option<&str>,
    kwargs: Kwargs,
) -> Result<Value, Error> {
    let mut groups = Vec::new();
    for group in filters::groupby(value, attribute, kwargs)?.try_iter()? {
        let items = group.get_item(&Value::from(1))?.try_iter()?.collect();
        groups.push(Value::from_object(Group {
            grouper: group.get_item(&Value::from(0))?,
            list: iterable(items),
        }));
    }
    Ok(Value::from(groups))
}

/// The bounds of a slice as numbers, or `None` if MiniJinja refuses one of them.
///
/// `none` stands for an omitted bound; an omitted step is 1.
pub(super) fn slice_bounds(bounds: &[Value; 3]) -> Option<(Option<i64>, Option<i64>, i64)> {
    let mut numbers = [None; 3];
    for (number, bound) in numbers.iter_mut().zip(bounds) {
        if !bound.is_none() {
            *number = Some(i64::try_from(bound.clone()).ok()?);
        }
    }
    let [start, stop, step] = numbers;
    let step = step.unwrap_or(1);
    (step != 0).then_some((start, stop, step))
}

/// Whether `value` is one the functions above take: a sequence or an iterable.
pub(super) fn is_sequence(value: &Value) -> bool {
    matches!(value.kind(), ValueKind::Seq | ValueKind::Iterable)
}

#[cfg(test)]
#[path = "containers_tests.rs"]
mod tests;
