//! Run-time checks of how deep the values of a template nest.
//!
//! MiniJinja compares, prints, and drops nested containers by native
//! recursion without a limit. The guard finds the places of a template where
//! a value may have become too deep (see `guard`) and sends the value through
//! one of two filters there. No other place is checked, so what follows
//! applies to a template only where the guard has put a check:
//!
//! - `__bounded_nesting`, where a value is stored or passed on, refuses a
//!   value that nests deeper than 208 levels (`guard::VALUE_NESTING`);
//! - `__bounded_operand`, where an operation descends into a value, also
//!   refuses a value that holds a namespace.
//!
//! What a template prints passes the second check if MiniJinja's own
//! `Display` prints it ([`check_printed`]), in every template.
//!
//! # What counts
//!
//! A list, map, or iterable is one level deeper than its deepest item, key, or
//! value. Three objects of MiniJinja need care:
//!
//! - A namespace is the only container a template can change after creating
//!   it, and may hold itself. Here it is one level whatever it holds:
//!   dropping a value never drops a namespace, because the render's
//!   `NamespaceRegistry` keeps every one of them until it has emptied them.
//!   Comparing does descend into it, hence the second filter.
//! - A `loop` keeps the items it iterates over and the arguments of the last
//!   `loop.changed(...)` where nothing outside can see them. Both were checked
//!   before it got them, so a `loop` itself nests at most two levels deeper
//!   than the limit and may be stored. Any container around it is refused, and
//!   so is an operand, which keeps loops out of the arguments of
//!   `loop.changed(...)`: no loop can hold another one.
//! - A macro keeps the variables it uses, but MiniJinja's own registry of
//!   these closures outlives every value.
//!
//! The sandbox's own containers hold nothing that cannot be seen (see
//! `containers`).
//!
//! # Cost
//!
//! The walk keeps its own stack, so it needs no more native stack for a deep
//! value than for a flat one. It remembers the depth of every list and map,
//! which never change, and keeps them alive so that no other value can take
//! their address. A loop that wraps a value once per iteration therefore pays
//! for the new container only. Iterables that compute their items are walked
//! each time; [`Measured::visits`] bounds the total.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, PoisonError},
};

use minijinja::{Environment, Error, ErrorKind, State, Value, value::ValueKind};

use super::{
    super::guard::CONTEXT_NESTING, NESTING_FILTER, OPERAND_FILTER, RenderLimits,
    containers::SliceView, limit_error, limits,
};

/// Items every render may inspect, whatever its limits.
const LEAST_VISITS: usize = 1 << 24;

/// What the walk learned about a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    /// Containers on the longest path into it, itself included.
    depth: usize,
    /// Whether it is or holds a namespace.
    namespace: bool,
}

/// The shape of a string, number, or function.
const LEAF: Shape = Shape {
    depth: 0,
    namespace: false,
};

/// A container whose items the walk is visiting.
struct Open {
    /// The container's address and the container, if its shape is worth remembering.
    identity: Option<(usize, Value)>,
    /// The items it has not visited yet.
    items: Box<dyn Iterator<Item = Value>>,
    /// The shape of the items visited so far: the deepest, and whether any holds a namespace.
    inside: Shape,
}

/// The shapes measured during one render.
#[derive(Debug)]
struct Measured {
    /// Lists and maps by address, each kept alive so that the address stays its own.
    shapes: HashMap<usize, (Value, Shape)>,
    /// Items inspected so far.
    visits: usize,
    /// Most items this render may inspect.
    limit: usize,
    /// Most levels a value may nest.
    levels: usize,
}

impl Measured {
    /// Nothing measured yet, for a render that may inspect `limit` items and nest `levels` levels.
    fn new(limit: usize, levels: usize) -> Self {
        Self {
            shapes: HashMap::new(),
            visits: 0,
            limit,
            levels,
        }
    }

    /// The shape of `value`, or an error if it nests deeper than [`Self::levels`].
    fn shape(&mut self, value: &Value) -> Result<Shape, Error> {
        let mut open: Vec<Open> = Vec::new();
        let mut finished = self.enter(value, &mut open)?;
        loop {
            // A finished value is an item of the container around it.
            let Some(container) = open.last_mut() else {
                return Ok(finished.unwrap_or(LEAF));
            };
            if let Some(shape) = finished.take() {
                container.inside.depth = container.inside.depth.max(shape.depth);
                container.inside.namespace |= shape.namespace;
            }
            if let Some(item) = container.items.next() {
                self.visits =
                    limits::charged_total(self.visits, 1, self.limit).ok_or_else(|| {
                        limit_error(format!(
                            "checking how deep values nest took more than {} steps",
                            self.limit
                        ))
                    })?;
                finished = self.enter(&item, &mut open)?;
            } else if let Some(container) = open.pop() {
                let shape = Shape {
                    depth: container.inside.depth + 1,
                    namespace: container.inside.namespace,
                };
                if let Some((address, value)) = container.identity {
                    self.shapes.insert(address, (value, shape));
                }
                finished = Some(shape);
            }
        }
    }

    /// Returns the shape of `value` if that needs no walk; otherwise adds it to `open`.
    fn enter(&self, value: &Value, open: &mut Vec<Open>) -> Result<Option<Shape>, Error> {
        let Some(object) = value.as_object() else {
            return Ok(Some(LEAF));
        };
        if is_loop(value) {
            return Err(limit_error(
                "`loop` is used as a value where its nesting cannot be checked".to_owned(),
            ));
        }
        // A view keeps its whole list alive.
        let base = value
            .downcast_object_ref::<SliceView>()
            .map(|view| Value::from_dyn_object(Arc::clone(view.base())));
        let container = base.as_ref().unwrap_or(value);
        let address = address(container);
        let known = if object.type_name().ends_with("::Namespace") {
            Some(Shape {
                depth: 1,
                namespace: true,
            })
        } else {
            address
                .and_then(|address| self.shapes.get(&address))
                .map(|&(_, shape)| shape)
        };
        let items = match known {
            Some(_) => None,
            // A function has no items.
            None => match items(container) {
                Some(items) => Some(items),
                None => return Ok(Some(LEAF)),
            },
        };
        let depth = known.map_or(1, |shape| shape.depth);
        if open.len() + depth > self.levels {
            return Err(limit_error(format!(
                "a value nests lists and maps deeper than {} levels",
                self.levels
            )));
        }
        if let Some(items) = items {
            open.push(Open {
                identity: address.map(|address| (address, container.clone())),
                items,
                inside: LEAF,
            });
        }
        Ok(known)
    }
}

/// Whether `value` is a `loop`, whose type is private to MiniJinja.
fn is_loop(value: &Value) -> bool {
    value
        .as_object()
        .is_some_and(|object| object.type_name().ends_with("::Loop"))
}

/// The address of a list or map, which identifies it as long as it is alive.
///
/// Other containers compute their items, so their parts have no lasting address.
fn address(value: &Value) -> Option<usize> {
    if let Some(list) = value.downcast_object_ref::<Vec<Value>>() {
        return Some(std::ptr::from_ref(list).addr());
    }
    value
        .downcast_object_ref::<BTreeMap<Value, Value>>()
        .map(|map| std::ptr::from_ref(map).addr())
}

/// The items of a list or iterable, or the keys and values of a map; `None` for anything else.
fn items(value: &Value) -> Option<Box<dyn Iterator<Item = Value>>> {
    let items = value.try_iter().ok()?;
    if value.kind() != ValueKind::Map {
        return Some(Box::new(items));
    }
    let map = value.clone();
    Some(Box::new(items.flat_map(move |key| {
        let item = map.get_item(&key).unwrap_or_default();
        [key, item]
    })))
}

/// Registers both checks for a render with `limits` whose values may nest `levels` levels.
///
/// The filters alone own what they remember, so it is dropped with the
/// environment, while the `NamespaceRegistry` still holds every namespace.
pub(crate) fn install_nesting_checks(
    environment: &mut Environment<'_>,
    limits: RenderLimits,
    levels: usize,
) {
    let limit = limits.total_bytes.max(LEAST_VISITS);
    let measured = Arc::new(Mutex::new(Measured::new(limit, levels)));
    for (name, operand) in [(NESTING_FILTER, false), (OPERAND_FILTER, true)] {
        let measured = Arc::clone(&measured);
        environment.add_filter(name, move |value: Value| -> Result<Value, Error> {
            if !operand && is_loop(&value) {
                return Ok(value);
            }
            let mut measured = measured.lock().unwrap_or_else(PoisonError::into_inner);
            let shape = measured.shape(&value)?;
            if operand && shape.namespace {
                return Err(limit_error(
                    "a value that holds a namespace is compared, filtered, or printed where its \
                     nesting cannot be checked"
                        .to_owned(),
                ));
            }
            Ok(value)
        });
    }
}

/// Refuses a value that MiniJinja's own `Display` cannot print within the native stack.
///
/// It recurses once per level, and forever into a namespace that holds itself.
/// A string, number, or function has no levels.
pub(crate) fn check_displayed(state: &State<'_, '_>, value: &Value) -> Result<(), Error> {
    if value.as_object().is_none() {
        return Ok(());
    }
    state
        .apply_filter(OPERAND_FILTER, std::slice::from_ref(value))
        .map(drop)
}

/// Refuses a value that no renderer may print within the native stack (see [`check_displayed`]).
///
/// `pycompat` prints lists and maps itself and stops after 256 levels. Only
/// what computes its items (a slice, `x|zip`, `x|reverse`) goes to `Display`.
pub(crate) fn check_printed(state: &State<'_, '_>, value: &Value) -> Result<(), Error> {
    if matches!(value.kind(), ValueKind::Seq | ValueKind::Map) {
        return Ok(());
    }
    check_displayed(state, value)
}

/// Refuses a template context that nests deeper than [`CONTEXT_NESTING`].
///
/// Serializing and converting the context recurse once per level as well, so
/// this comes first. It keeps its own stack.
pub(crate) fn check_context(context: &serde_json::Value) -> Result<(), Error> {
    let mut pending = vec![(context, 1)];
    while let Some((value, depth)) = pending.pop() {
        let nested = |item: &&serde_json::Value| item.is_array() || item.is_object();
        let before = pending.len();
        match value {
            serde_json::Value::Array(items) => {
                pending.extend(items.iter().filter(nested).map(|item| (item, depth + 1)));
            }
            serde_json::Value::Object(entries) => {
                pending.extend(
                    entries
                        .values()
                        .filter(nested)
                        .map(|item| (item, depth + 1)),
                );
            }
            _ => {}
        }
        if pending.len() > before && depth == CONTEXT_NESTING {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("the chat template context's nesting exceeds {CONTEXT_NESTING} levels"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "nesting_tests.rs"]
mod tests;
