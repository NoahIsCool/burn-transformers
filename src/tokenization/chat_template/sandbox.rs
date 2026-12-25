//! Resource limits for one chat-template render, and the bounded operations that enforce them.
//!
//! MiniJinja meters a template with fuel, one unit per VM instruction, but a
//! single instruction can do unbounded work: `'ab' * n` allocates `2n` bytes,
//! `s ~ s` doubles a string, `l + l` builds a lazy chain whose iteration cost
//! doubles with every concatenation, and `x | indent(n)` pads every line. The
//! engine has no hook for any of these, so this module supplies replacements
//! that check sizes *before* allocating:
//!
//! - [`RenderLimits`] fixes, per render, the largest rendered prompt, the
//!   largest single string, the longest single sequence, and a cumulative
//!   budget for everything the bounded operations produce. Limits scale with
//!   the size of the caller's template context, so a long conversation is
//!   never refused for being long.
//! - [`RenderBudget`] is the per-render counter those operations charge. It
//!   counts *production*, not live memory (MiniJinja does not report frees),
//!   so it bounds what they can keep alive; transient copies inside MiniJinja
//!   and Rust's string growth add a small constant factor on top.
//! - The `__bounded_*` filters implement `+`, `~`, `*`, and slicing
//!   (`value[a:b:c]`) with MiniJinja's exact semantics plus those checks, and
//!   charge `*sequence` / `**mapping` call arguments, which the engine copies.
//!   The source rewrite in the `guard` module routes every binary use of the
//!   operators, every slice, and every splat to them. Sequences are
//!   materialized as lists instead of MiniJinja's lazy chains, which is also
//!   what Python's Jinja2 (and so Hugging Face) produces.
//! - [`install`] also replaces the builtin filters whose output size is set by
//!   an argument (`indent`, `replace`, `format`, `batch`, `slice`, `chain`) or
//!   that print arbitrary values with MiniJinja's `Display` (`upper`, `lower`,
//!   `title`, `capitalize`, `escape`, `pprint`, and the `startingwith` and
//!   `endingwith` tests) with bounded versions, charges the builtins that
//!   copy their input (`list`, `sort`, `unique`, `map`, `select`, `reject`,
//!   `selectattr`, `rejectattr`, `dictsort`, `groupby`, `reverse`, `lines`,
//!   and `dict()`), removes `debug()`, and replaces the `divisibleby` test and
//!   the `range` function, which panic for some numbers, with checked ones.
//! - Slices, `reverse`, `zip`, `chain`, and `groupby` return containers of
//!   this module instead of MiniJinja's lazy views, which keep values alive
//!   that nothing outside can see (`containers`, with the verified index
//!   arithmetic of `slices`).
//! - The `__bounded_nesting` and `__bounded_operand` filters refuse a value
//!   that nests too deeply for MiniJinja's recursion, and [`check_context`]
//!   does so for the template's context (`nesting`).
//! - [`NamespaceRegistry`] records (and charges) every namespace a render
//!   creates and, through [`CycleBreaker`], clears their reference-holding
//!   attributes when the render ends, so reference cycles
//!   (`{% set ns.me = ns %}`) cannot outlive it; [`CleanupPlan`] keeps that
//!   clearing proportional to what the render built.
//!
//! Numbers keep MiniJinja's own arithmetic: the bounded operators delegate
//! every operand pair they do not size-check to the engine's operator.

use core::fmt;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use minijinja::{
    Environment, Error, ErrorKind, State, Value, filters, functions, tests as builtin_tests,
    value::{Kwargs, Rest, ValueKind},
};

mod containers; // Slices, zipped rows, and merged maps that hide nothing they hold.
mod nesting; // Run-time checks of how deep values nest.
mod slices; // Index arithmetic of slices (Verus-verified).

pub(crate) use super::limits::RenderLimits;
use super::{formats, guard::VALUE_NESTING, limits, scan};
use containers::is_sequence;
pub(crate) use nesting::{check_context, check_printed, install_nesting_checks};

/// Filter that implements `left + right` (see [`bounded_add`]).
pub(crate) const ADD_FILTER: &str = "__bounded_add";
/// Filter that implements `left ~ right` (see [`bounded_concat`]).
pub(crate) const CONCAT_FILTER: &str = "__bounded_concat";
/// Filter that implements `left * right` (see [`bounded_multiply`]).
pub(crate) const MULTIPLY_FILTER: &str = "__bounded_mul";
/// Filter that implements `value[start:stop:step]` (see [`bounded_slice`]).
pub(crate) const SLICE_FILTER: &str = "__bounded_slice";
/// Filter that charges a `*sequence` or `**mapping` call argument (see [`bounded_splat`]).
pub(crate) const SPLAT_FILTER: &str = "__bounded_splat";

/// Filter that refuses a value nested too deeply to be stored (see `nesting`).
pub(crate) const NESTING_FILTER: &str = "__bounded_nesting";
/// Filter that refuses a value nested too deeply to be printed or compared (see `nesting`).
pub(crate) const OPERAND_FILTER: &str = "__bounded_operand";
/// Most `map` filters that `values|map('map', 'map', ..., filter)` nests.
///
/// Each one calls the next by native recursion.
pub(crate) const NESTED_MAPS: usize = 8;

/// Bytes charged per sequence item: one MiniJinja `Value`.
const ITEM_BYTES: usize = size_of::<Value>();

impl RenderLimits {
    /// Limits for a template context that serializes to `context_bytes` of JSON.
    ///
    /// Every product saturates, so even an absurd context size yields valid
    /// (merely huge) limits rather than an overflow.
    pub(crate) fn for_context_bytes(context_bytes: usize) -> Self {
        limits::render_limits(context_bytes)
    }

    /// Limits for `context`, measured as its compact JSON serialization.
    pub(crate) fn for_context(context: &serde_json::Value) -> Self {
        let mut counter = ByteCounter(0);
        // Writing into a counter cannot fail; a failure would only shrink the limit.
        let _ = serde_json::to_writer(&mut counter, context);
        Self::for_context_bytes(counter.0)
    }
}

/// An [`io::Write`] sink that only counts bytes, for sizing a serialization without storing it.
struct ByteCounter(
    /// Total bytes written so far; saturates instead of overflowing.
    usize,
);

impl io::Write for ByteCounter {
    /// Counts `buffer` and discards it.
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(buffer.len());
        Ok(buffer.len())
    }

    /// Nothing is buffered.
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The per-render production counter that bounded operations charge.
///
/// MiniJinja may call filters from any thread it runs on, so the counter is
/// atomic; one render runs on one thread, so `Relaxed` ordering suffices.
#[derive(Debug)]
pub(crate) struct RenderBudget {
    /// Fixed limits of this render.
    limits: RenderLimits,
    /// Bytes produced so far by every bounded operation, at most `limits.total_bytes`.
    produced: AtomicUsize,
}

impl RenderBudget {
    /// A fresh budget with nothing produced.
    pub(crate) fn new(limits: RenderLimits) -> Self {
        Self {
            limits,
            produced: AtomicUsize::new(0),
        }
    }

    /// The limits of this render.
    pub(crate) fn limits(&self) -> RenderLimits {
        self.limits
    }

    /// Bytes produced so far.
    pub(crate) fn produced(&self) -> usize {
        self.produced.load(Ordering::Relaxed)
    }

    /// Largest text an operation may still produce: the per-value limit or the remaining budget.
    ///
    /// Exactly the largest `bytes` that [`Self::reserve_text`] accepts now
    /// (see [`limits::text_allowance`]).
    pub(crate) fn text_allowance(&self) -> usize {
        limits::text_allowance(self.limits, self.produced())
    }

    /// Charges a string of `bytes` produced by `operation`, or explains which limit it exceeds.
    pub(crate) fn reserve_text(&self, bytes: usize, operation: &str) -> Result<(), Error> {
        if bytes > self.limits.value_bytes {
            return Err(limit_error(format!(
                "{operation} would produce {bytes} bytes, above the {}-byte limit for one value",
                self.limits.value_bytes
            )));
        }
        self.charge(bytes, operation)
    }

    /// Charges a sequence of `items` produced by `operation`, or explains which limit it exceeds.
    pub(crate) fn reserve_items(&self, items: usize, operation: &str) -> Result<(), Error> {
        self.reserve_copies(items, 1, operation)
    }

    /// Charges `items` new items of `values_per_item` values each, produced by `operation`.
    ///
    /// The per-sequence limit applies to `items`, the length of the longest
    /// sequence the operation builds; the cumulative budget is charged for
    /// every value (`items * values_per_item * 24` bytes).
    pub(crate) fn reserve_copies(
        &self,
        items: usize,
        values_per_item: usize,
        operation: &str,
    ) -> Result<(), Error> {
        if items > self.limits.sequence_items {
            return Err(limit_error(format!(
                "{operation} would produce {items} items, above the {}-item limit for one sequence",
                self.limits.sequence_items
            )));
        }
        self.charge(
            limits::copy_charge(items, values_per_item, ITEM_BYTES),
            operation,
        )
    }

    /// Adds `bytes` to the cumulative counter unless that would exceed the total budget.
    ///
    /// The compare-and-swap loop is what `fetch_update` does; that method is
    /// deprecated in favor of `try_update`, which is newer than the MSRV.
    fn charge(&self, bytes: usize, operation: &str) -> Result<(), Error> {
        let total = self.limits.total_bytes;
        let mut produced = self.produced.load(Ordering::Relaxed);
        loop {
            let Some(next) = limits::charged_total(produced, bytes, total) else {
                return Err(limit_error(format!(
                    "{operation} would raise the bytes this render has produced from {produced} past its {total}-byte budget"
                )));
            };
            match self.produced.compare_exchange_weak(
                produced,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(current) => produced = current,
            }
        }
    }
}

/// A resource-limit error with the sandbox's prefix.
fn limit_error(detail: String) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("chat template resource limit: {detail}"),
    )
}

/// A [`fmt::Write`] buffer that refuses to grow past a fixed number of bytes.
///
/// Formatting stops with [`fmt::Error`] at the first write that would exceed
/// the limit, so printing a value whose text is enormous costs at most the
/// limit in time and memory.
#[derive(Debug, Default)]
pub(crate) struct LimitedText {
    /// Text written so far, never longer than `limit`.
    text: String,
    /// Largest permitted length in bytes.
    limit: usize,
    /// Whether a write was refused.
    exceeded: bool,
}

impl LimitedText {
    /// An empty buffer that holds at most `limit` bytes.
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            text: String::new(),
            limit,
            exceeded: false,
        }
    }

    /// Whether a write was refused.
    pub(crate) fn exceeded(&self) -> bool {
        self.exceeded
    }

    /// The text written so far.
    pub(crate) fn into_string(self) -> String {
        self.text
    }
}

impl fmt::Write for LimitedText {
    /// Appends `text` if it fits, else records the overflow and fails.
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if !limits::appended_within(self.text.len(), text.len(), self.limit) {
            self.exceeded = true;
            return Err(fmt::Error);
        }
        self.text.push_str(text);
        Ok(())
    }
}

/// Formats `value` with MiniJinja's `Display` (`{}`) within the budget and charges the result.
///
/// This is the text MiniJinja's `~`, `Cow<str>` arguments, and `escape` use
/// for non-strings; containers that hold one value many times can print far
/// more text than they occupy, so the size is checked while printing.
pub(crate) fn display_within(
    budget: &RenderBudget,
    value: &Value,
    operation: &str,
) -> Result<String, Error> {
    let mut text = LimitedText::new(budget.text_allowance());
    if fmt::Write::write_fmt(&mut text, format_args!("{value}")).is_err() {
        return Err(printing_error(budget, operation, text.exceeded()));
    }
    let text = text.into_string();
    budget.reserve_text(text.len(), operation)?;
    Ok(text)
}

/// The error for a print that failed, distinguishing the limit from a value's own failure.
fn printing_error(budget: &RenderBudget, operation: &str, exceeded: bool) -> Error {
    if exceeded {
        limit_error(format!(
            "{operation} would print more than the {} bytes this render may still produce",
            budget.text_allowance()
        ))
    } else {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("{operation} failed to print a value"),
        )
    }
}

/// Converts an argument to text the way MiniJinja's `Cow<str>` arguments do, within the budget.
///
/// Strings pass through without a copy; keyword arguments are refused, as
/// MiniJinja refuses them; every other value is printed with `Display`.
fn text_argument<'a>(
    budget: &RenderBudget,
    value: &'a Value,
    operation: &str,
) -> Result<Cow<'a, str>, Error> {
    if let Some(text) = string_operand(value) {
        return Ok(Cow::Borrowed(text));
    }
    if value.is_kwargs() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "cannot convert kwargs to string",
        ));
    }
    display_within(budget, value, operation).map(Cow::Owned)
}

/// [`text_argument`] for an argument that may be missing.
fn optional_text_argument<'a>(
    budget: &RenderBudget,
    value: Option<&'a Value>,
    operation: &str,
) -> Result<Option<Cow<'a, str>>, Error> {
    value
        .map(|value| text_argument(budget, value, operation))
        .transpose()
}

/// The text of the message that a template ends its own render with, within the budget.
///
/// MiniJinja would print whatever it is given as its `String` argument, with
/// no limit on the text or on the native stack.
pub(crate) fn message_text(
    budget: &RenderBudget,
    state: &State<'_, '_>,
    message: &Value,
) -> Result<String, Error> {
    nesting::check_displayed(state, message)?;
    text_argument(budget, message, "the message of raise_exception()").map(Cow::into_owned)
}

// Bounded operators.

/// The engine operators the bounded filters delegate to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    /// `+`.
    Add,
    /// `*`.
    Multiply,
}

impl Operator {
    /// The expression that applies the engine's own operator to `left` and `right`.
    fn expression(self) -> &'static str {
        match self {
            Self::Add => "left + right",
            Self::Multiply => "left * right",
        }
    }
}

/// Applies MiniJinja's own operator, for operands whose result size is not a concern.
///
/// Numbers (checked `i128` and `f64` arithmetic) and every error case go
/// through the engine, so results and messages stay exactly MiniJinja's.
/// The two-variable expression is not a constant, so it is never folded.
/// Its errors are located in the helper expression (`<expression>:1`), and
/// MiniJinja only adds the template's location to an error without one, so
/// they are re-created without a location: the render then reports the
/// line of the operator in the template, as it would for the plain operator.
fn engine_operation(
    state: &State<'_, '_>,
    operator: Operator,
    left: Value,
    right: Value,
) -> Result<Value, Error> {
    state
        .env()
        .compile_expression(operator.expression())
        .and_then(|expression| {
            expression.eval(minijinja::context! { left => left, right => right })
        })
        .map_err(|error| without_location(&error))
}

/// A copy of `error` with its kind and detail but no template location.
fn without_location(error: &Error) -> Error {
    match error.detail() {
        Some(detail) => Error::new(error.kind(), detail.to_owned()),
        None => Error::from(error.kind()),
    }
}

/// Collects every item of `values` into one list of at most the sequence limit.
///
/// Iteration stops one item past the limit, so a lazy iterable of unknown
/// (or enormous) length costs at most the limit to reject.
fn collect_items<'a>(
    budget: &RenderBudget,
    values: impl IntoIterator<Item = &'a Value>,
    operation: &str,
) -> Result<Vec<Value>, Error> {
    let mut parts = Vec::new();
    for value in values {
        parts.push(value.try_iter()?);
    }
    collect_bounded(budget, parts.into_iter().flatten(), operation)
}

/// Collects `items` into one charged list of at most the sequence limit.
fn collect_bounded(
    budget: &RenderBudget,
    items: impl Iterator<Item = Value>,
    operation: &str,
) -> Result<Vec<Value>, Error> {
    let limit = budget.limits().sequence_items;
    let mut collected = Vec::new();
    for item in items {
        if collected.len() == limit {
            return Err(limit_error(format!(
                "{operation} would produce more than the {limit}-item limit for one sequence"
            )));
        }
        collected.push(item);
    }
    budget.reserve_items(collected.len(), operation)?;
    Ok(collected)
}

/// `left + right` with MiniJinja's semantics and bounded results.
///
/// - Two sequences concatenate into a list of at most the sequence limit
///   (MiniJinja builds a lazy chain; Python's Jinja2 builds a list).
/// - Two strings concatenate exactly as MiniJinja's `[left, right].concat()`,
///   after the length is checked.
/// - Everything else (numbers, and the type errors of mixed operands) is the
///   engine's own `+`.
pub(crate) fn bounded_add(
    state: &State<'_, '_>,
    budget: &RenderBudget,
    left: Value,
    right: Value,
) -> Result<Value, Error> {
    if is_sequence(&left) && is_sequence(&right) {
        return collect_items(budget, [&left, &right], "sequence concatenation `+`")
            .map(Value::from);
    }
    if let (Some(first), Some(second)) = (string_operand(&left), string_operand(&right)) {
        budget.reserve_text(
            first.len().saturating_add(second.len()),
            "string concatenation `+`",
        )?;
        return Ok(Value::from([first, second].concat()));
    }
    engine_operation(state, Operator::Add, left, right)
}

/// The text of a string operand, as MiniJinja's `+` coerces it (not bytes).
fn string_operand(value: &Value) -> Option<&str> {
    (value.kind() == ValueKind::String)
        .then(|| value.as_str())
        .flatten()
}

/// `left ~ right`: both operands printed with `Display` into one string, within the budget.
///
/// This is MiniJinja's `format!("{left}{right}")`, including its spelling of
/// booleans and `none` and the empty text of undefined values.
pub(crate) fn bounded_concat(
    budget: &RenderBudget,
    left: &Value,
    right: &Value,
) -> Result<Value, Error> {
    /// Operation name quoted by limit and printing errors.
    const OPERATION: &str = "string concatenation `~`";
    let mut text = LimitedText::new(budget.text_allowance());
    if fmt::Write::write_fmt(&mut text, format_args!("{left}{right}")).is_err() {
        return Err(printing_error(budget, OPERATION, text.exceeded()));
    }
    let text = text.into_string();
    budget.reserve_text(text.len(), OPERATION)?;
    Ok(Value::from(text))
}

/// `left * right` with MiniJinja's semantics and bounded results.
///
/// - A string times a non-negative integer (either order, the left operand
///   checked first) repeats the string, after `len * count` is checked
///   without overflow; any other count fails with MiniJinja's message.
/// - A sequence times a count repeats its items into a list of at most the
///   sequence limit (MiniJinja builds a lazy repetition), with MiniJinja's
///   messages for a non-integer count and an unsized iterable.
/// - Everything else is the engine's own `*`.
pub(crate) fn bounded_multiply(
    state: &State<'_, '_>,
    budget: &RenderBudget,
    left: Value,
    right: Value,
) -> Result<Value, Error> {
    if let Some((text, count)) = left
        .as_str()
        .map(|text| (text, &right))
        .or_else(|| right.as_str().map(|text| (text, &left)))
    {
        let count = count.as_usize().ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidOperation,
                "strings can only be multiplied with integers",
            )
        })?;
        let bytes = limits::repeated_size(text.len(), count).ok_or_else(|| {
            limit_error(format!(
                "string repetition `*` of {} bytes {count} times overflows",
                text.len()
            ))
        })?;
        budget.reserve_text(bytes, "string repetition `*`")?;
        return Ok(Value::from(text.repeat(count)));
    }
    // Like MiniJinja: the first operand that is an object is the candidate,
    // and it is repeated only when it is a sequence; a map on the left with a
    // list on the right is therefore the engine's type error.
    let candidate = if left.as_object().is_some() {
        Some((&left, &right))
    } else if right.as_object().is_some() {
        Some((&right, &left))
    } else {
        None
    };
    if let Some((sequence, count)) = candidate.filter(|(sequence, _)| is_sequence(sequence)) {
        return repeat_sequence(budget, sequence, count);
    }
    engine_operation(state, Operator::Multiply, left, right)
}

/// `value[start:stop:step]` with MiniJinja's semantics and a charged result.
///
/// An omitted bound arrives as `none`, which is how MiniJinja compiles it. A
/// slice of a list is a view of it and costs nothing (see
/// [`containers::sliced`]). Slicing a string builds a new copy of at most the
/// input's size, which is charged before the filter returns it. The engine
/// does that for a positive step, slices everything else, and reports every
/// error.
pub(crate) fn bounded_slice(
    state: &State<'_, '_>,
    budget: &RenderBudget,
    value: Value,
    bounds: [Value; 3],
) -> Result<Value, Error> {
    if let Some((start, stop, step)) = containers::slice_bounds(&bounds) {
        if is_sequence(&value) {
            return containers::sliced(budget, &value, start, stop, step);
        }
        if step < 0
            && value.kind() == ValueKind::String
            && let Some(text) = value.as_str()
        {
            let sliced = containers::sliced_text(text, start, stop, step);
            budget.reserve_text(sliced.len(), "slice `[:]`")?;
            return Ok(Value::from(sliced));
        }
    }
    let [start, stop, step] = bounds;
    let sliced = state
        .env()
        .compile_expression("value[start:stop:step]")
        .and_then(|expression| expression.eval(minijinja::context! { value, start, stop, step }))
        .map_err(|error| without_location(&error))?;
    let copied = match sliced.kind() {
        ValueKind::String => sliced.as_str().map_or(0, str::len),
        ValueKind::Bytes => sliced.as_bytes().map_or(0, <[u8]>::len),
        _ => 0,
    };
    budget.reserve_text(copied, "slice `[:]`")?;
    Ok(sliced)
}

/// Charges a `*sequence` or `**mapping` call argument, which MiniJinja copies into the call.
///
/// A sized operand is charged one value per item (or entry) and passed on
/// unchanged; a lazy iterable of unknown length is collected into a list
/// within the limits, which the call would have collected anyway; anything
/// else passes through for the call to reject as MiniJinja does.
pub(crate) fn bounded_splat(budget: &RenderBudget, value: Value) -> Result<Value, Error> {
    charge_copy(budget, value, 1, "argument unpacking")
}

/// Repeats the items of `sequence` `count` times into one bounded list.
fn repeat_sequence(budget: &RenderBudget, sequence: &Value, count: &Value) -> Result<Value, Error> {
    /// Operation name quoted by the overflow and budget limit errors.
    const OPERATION: &str = "sequence repetition `*`";
    let count = count.as_usize().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            "sequences and iterables can only be multiplied with integers",
        )
    })?;
    let length = sequence.len().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            "cannot repeat unsized iterables",
        )
    })?;
    let items = limits::repeated_size(length, count).ok_or_else(|| {
        limit_error(format!(
            "{OPERATION} of {length} items {count} times overflows"
        ))
    })?;
    budget.reserve_items(items, OPERATION)?;
    let once = sequence.try_iter()?.collect::<Vec<_>>();
    // No limit stops `[] * 9223372036854775807`, whose rounds add nothing.
    let rounds = if once.is_empty() { 0 } else { count };
    let mut repeated = Vec::with_capacity(items);
    for _ in 0..rounds {
        repeated.extend(once.iter().take(length).cloned());
    }
    Ok(Value::from(repeated))
}

// Bounded replacements for builtin filters and tests.

/// Installs the bounded operators and every bounded builtin replacement in `environment`.
///
/// Filters and tests registered here shadow MiniJinja's builtins of the same
/// name; templates cannot redefine filters, so the replacements always apply.
pub(crate) fn install(environment: &mut Environment<'_>, budget: &Arc<RenderBudget>) {
    let shared = Arc::clone(budget);
    environment.add_filter(
        ADD_FILTER,
        move |state: &State<'_, '_>, left: Value, right: Value| {
            bounded_add(state, &shared, left, right)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(CONCAT_FILTER, move |left: Value, right: Value| {
        bounded_concat(&shared, &left, &right)
    });
    let shared = Arc::clone(budget);
    environment.add_filter(
        MULTIPLY_FILTER,
        move |state: &State<'_, '_>, left: Value, right: Value| {
            bounded_multiply(state, &shared, left, right)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        SLICE_FILTER,
        move |state: &State<'_, '_>, value: Value, start: Value, stop: Value, step: Value| {
            bounded_slice(state, &shared, value, [start, stop, step])
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(SPLAT_FILTER, move |value: Value| {
        bounded_splat(&shared, value)
    });
    install_text_filters(environment, budget);
    install_sized_filters(environment, budget);
    install_copying_builtins(environment, budget);
    install_nesting_checks(environment, budget.limits(), VALUE_NESTING);
    environment.add_test("divisibleby", is_divisible_by);
    environment.add_function("range", range);
}

/// MiniJinja's `range` function without its overflow for a negative step.
///
/// The builtin adds the distance and the step before it divides, which panics
/// for numbers near the ends of the integers in a build with overflow checks.
/// The verified [`slices::falling_count`] counts exactly the same items
/// everywhere else.
fn range(lower: isize, upper: Option<isize>, step: Option<isize>) -> Result<Value, Error> {
    /// Most items of a range, the builtin's own limit.
    const LIMIT: u64 = 100_000;
    let Some(step) = step.filter(|step| *step < 0) else {
        return functions::range(lower, upper, step);
    };
    let (start, end) = upper.map_or((0, lower), |upper| (lower, upper));
    let (start, step) = (start as i64, step.unsigned_abs() as u64);
    let count = slices::falling_count(start, end as i64, step);
    if count > LIMIT {
        // The builtin's error for any range that is too long.
        return functions::range(isize::MAX, None, None);
    }
    Ok(Value::make_iterable(move || {
        (0..count as usize).map(move |k| slices::falling_item(start, step, k as u64))
    }))
}

/// MiniJinja's `divisibleby` test without its integer panics.
///
/// The builtin computes `a % b` on `i128` unchecked, which panics for
/// `b = 0` and overflows for `i128::MIN % -1`; the render's `catch_unwind`
/// would turn that into an error, but only where panics unwind. Jinja2
/// raises `ZeroDivisionError` for a zero divisor, so integer zero is an
/// error here, every integer is divisible by `-1`, and all other operands
/// (floats, whose remainder by zero is NaN and so `false`, and non-numbers)
/// go to the builtin unchanged.
fn is_divisible_by(value: &Value, other: &Value) -> Result<bool, Error> {
    if value.is_integer() && other.is_integer() {
        match i128::try_from(other.clone()) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "divisibleby: integer division or modulo by zero",
                ));
            }
            Ok(-1) => return Ok(true),
            _ => {}
        }
    }
    Ok(builtin_tests::is_divisibleby(value, other))
}

/// Replaces the builtins that print arbitrary values: case changes, `escape`, `pprint`, and two tests.
fn install_text_filters(environment: &mut Environment<'_>, budget: &Arc<RenderBudget>) {
    /// A builtin `fn(Cow<str>) -> String` filter.
    type CaseFilter = fn(Cow<'_, str>) -> String;
    for (name, filter) in [
        ("upper", filters::upper as CaseFilter),
        ("lower", filters::lower),
        ("title", filters::title),
        ("capitalize", filters::capitalize),
    ] {
        let shared = Arc::clone(budget);
        environment.add_filter(name, move |value: Value| -> Result<String, Error> {
            let text = text_argument(&shared, &value, name)?;
            // Unicode case mapping can lengthen text (`ß` -> `SS`) by at most 3x.
            shared.reserve_text(text.len().saturating_mul(3), name)?;
            Ok(filter(text))
        });
    }
    for name in ["escape", "e"] {
        let shared = Arc::clone(budget);
        environment.add_filter(
            name,
            move |state: &State<'_, '_>, value: Value| -> Result<Value, Error> {
                // HTML escaping writes at most six bytes (`&quot;`) per input byte.
                if value.as_str().is_none() {
                    let text = display_within(&shared, &value, name)?;
                    shared.reserve_text(text.len().saturating_mul(6), name)?;
                    return filters::escape(state, &Value::from(text));
                }
                let length = value.as_str().map_or(0, str::len);
                shared.reserve_text(length.saturating_mul(6), name)?;
                filters::escape(state, &value)
            },
        );
    }
    let shared = Arc::clone(budget);
    environment.add_filter("pprint", move |value: Value| -> Result<String, Error> {
        let mut text = LimitedText::new(shared.text_allowance());
        if fmt::Write::write_fmt(&mut text, format_args!("{value:#?}")).is_err() {
            return Err(printing_error(&shared, "pprint", text.exceeded()));
        }
        let text = text.into_string();
        shared.reserve_text(text.len(), "pprint")?;
        Ok(text)
    });
    /// A builtin `fn(Cow<str>, Cow<str>) -> bool` test.
    type AffixTest = fn(Cow<'_, str>, Cow<'_, str>) -> bool;
    for (name, test) in [
        ("startingwith", builtin_tests::is_startingwith as AffixTest),
        ("endingwith", builtin_tests::is_endingwith),
    ] {
        let shared = Arc::clone(budget);
        environment.add_test(
            name,
            move |value: Value, other: Value| -> Result<bool, Error> {
                let value = text_argument(&shared, &value, name)?;
                let other = text_argument(&shared, &other, name)?;
                Ok(test(value, other))
            },
        );
    }
}

/// Replaces the builtins whose output size an argument controls.
fn install_sized_filters(environment: &mut Environment<'_>, budget: &Arc<RenderBudget>) {
    let shared = Arc::clone(budget);
    environment.add_filter(
        "indent",
        move |value: Value,
              width: Option<usize>,
              first: Option<bool>,
              blank: Option<bool>,
              kwargs: Kwargs|
              -> Result<String, Error> {
            let text = text_argument(&shared, &value, "indent")?.into_owned();
            let resolved = match width {
                Some(width) => width,
                None => kwargs.peek::<Option<usize>>("width")?.unwrap_or(4),
            };
            // Every line gains at most `width` spaces and keeps its newline.
            let lines = scan::newlines(text.as_bytes()).saturating_add(1);
            shared.reserve_text(
                limits::indentation_bound(text.len(), lines, resolved),
                "indent",
            )?;
            filters::indent(text, width, first, blank, kwargs)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        "replace",
        move |state: &State<'_, '_>,
              value: Value,
              from: Value,
              to: Value|
              -> Result<String, Error> {
            let text = text_argument(&shared, &value, "replace")?;
            let from = text_argument(&shared, &from, "replace")?;
            let to = text_argument(&shared, &to, "replace")?;
            shared.reserve_text(replaced_length(&text, &from, &to, None), "replace")?;
            Ok(filters::replace(state, text, from, to))
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        "format",
        move |format: &str, arguments: Rest<Value>| -> Result<String, Error> {
            bounded_format(&shared, format, arguments)
        },
    );
    for name in ["batch", "slice"] {
        let shared = Arc::clone(budget);
        environment.add_filter(
            name,
            move |state: &State<'_, '_>,
                  value: Value,
                  count: usize,
                  fill: Option<Value>|
                  -> Result<Value, Error> {
                // `batch` pads its last group to `count` items and `slice`
                // builds `count` groups, so `count` itself must be bounded.
                let items = value.len().unwrap_or(0);
                shared.reserve_items(items.saturating_add(count), name)?;
                if name == "batch" {
                    filters::batch(state, value, count, fill)
                } else {
                    filters::slice(state, value, count, fill)
                }
            },
        );
    }
    let shared = Arc::clone(budget);
    environment.add_filter(
        "chain",
        move |value: Value, others: Rest<Value>| -> Result<Value, Error> {
            // Both the merged map and the joined list are materialized within
            // the limit.
            let mut parts = vec![value];
            parts.extend(others.0);
            if parts.iter().all(|part| part.kind() == ValueKind::Map) {
                return containers::merged(&shared, &parts);
            }
            collect_items(&shared, &parts, "chain").map(Value::from)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        "zip",
        move |value: Value, others: Rest<Value>| -> Result<Value, Error> {
            let mut operands = vec![value];
            operands.extend(others.0);
            containers::zipped(&shared, &operands)
        },
    );
}

/// Replaces the builtins that copy their input into a new container or string.
///
/// Each replacement charges its result before the builtin runs (see
/// [`charge_copy`]) and then calls MiniJinja's own implementation, so results
/// and error messages are unchanged. Without the charge, a template could
/// keep one input-sized copy per instruction alive (`{% set ns.l = [ns.l,
/// s|list] %}` in a loop), which no other limit bounds.
///
/// | Builtin | Values charged per input item |
/// |---|---|
/// | `list`, `sort`, `unique`, `map`, `select`, `reject`, `selectattr`, `rejectattr` | 1 |
/// | `dictsort` (a two-item list per entry), `groupby` (items, groups, and their lists) | 3 |
/// | `reverse` | text bytes for strings; none for lists and their slices, which it views; 1 for others |
/// | `lines` | one string per line plus the text's bytes |
/// | `dict(map, **kwargs)` | 2 (a key and a value) per entry |
///
/// `debug()` is removed: it prints the whole engine state, or its
/// arguments, with Rust's `Debug` without any limit, and Hugging Face's
/// Jinja2 environment has no such global.
fn install_copying_builtins(environment: &mut Environment<'_>, budget: &Arc<RenderBudget>) {
    let shared = Arc::clone(budget);
    environment.add_filter("list", move |state: &State<'_, '_>, value: Value| {
        filters::list(state, charge_copy(&shared, value, 1, "list")?)
    });
    let shared = Arc::clone(budget);
    environment.add_filter(
        "sort",
        move |state: &State<'_, '_>, value: Value, kwargs: Kwargs| {
            filters::sort(state, charge_copy(&shared, value, 1, "sort")?, kwargs)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        "unique",
        move |state: &State<'_, '_>, value: Value, kwargs: Kwargs| {
            filters::unique(state, charge_copy(&shared, value, 1, "unique")?, kwargs)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter(
        "map",
        move |state: &State<'_, '_>, value: Value, arguments: Rest<Value>| {
            let nested = arguments
                .iter()
                .take_while(|argument| argument.as_str() == Some("map"))
                .count();
            if nested > NESTED_MAPS {
                return Err(limit_error(format!(
                    "map applies `map` more than {NESTED_MAPS} times"
                )));
            }
            filters::map(state, charge_copy(&shared, value, 1, "map")?, arguments)
        },
    );
    for (name, reject) in [("select", false), ("reject", true)] {
        let shared = Arc::clone(budget);
        environment.add_filter(
            name,
            move |state: &State<'_, '_>,
                  value: Value,
                  test: Option<Value>,
                  arguments: Rest<Value>| {
                let test = optional_text_argument(&shared, test.as_ref(), name)?;
                let value = charge_copy(&shared, value, 1, name)?;
                if reject {
                    filters::reject(state, value, test, arguments)
                } else {
                    filters::select(state, value, test, arguments)
                }
            },
        );
    }
    for (name, reject) in [("selectattr", false), ("rejectattr", true)] {
        let shared = Arc::clone(budget);
        environment.add_filter(
            name,
            move |state: &State<'_, '_>,
                  value: Value,
                  attribute: Value,
                  test: Option<Value>,
                  arguments: Rest<Value>| {
                let attribute = text_argument(&shared, &attribute, name)?;
                let test = optional_text_argument(&shared, test.as_ref(), name)?;
                let value = charge_copy(&shared, value, 1, name)?;
                if reject {
                    filters::rejectattr(state, value, attribute, test, arguments)
                } else {
                    filters::selectattr(state, value, attribute, test, arguments)
                }
            },
        );
    }
    let shared = Arc::clone(budget);
    environment.add_filter("dictsort", move |value: Value, kwargs: Kwargs| {
        // Non-maps are MiniJinja's error, reported by the builtin.
        if value.kind() == ValueKind::Map {
            shared.reserve_copies(value.len().unwrap_or(0), 3, "dictsort")?;
        }
        filters::dictsort(&value, kwargs)
    });
    let shared = Arc::clone(budget);
    environment.add_filter(
        "groupby",
        move |value: Value, attribute: Option<Value>, kwargs: Kwargs| {
            let attribute = optional_text_argument(&shared, attribute.as_ref(), "groupby")?;
            let value = charge_copy(&shared, value, 3, "groupby")?;
            containers::grouped(value, attribute.as_deref(), kwargs)
        },
    );
    let shared = Arc::clone(budget);
    environment.add_filter("reverse", move |value: Value| match value.kind() {
        ValueKind::String | ValueKind::Bytes => {
            let bytes = value
                .as_str()
                .map(str::len)
                .or_else(|| value.as_bytes().map(<[u8]>::len))
                .unwrap_or(0);
            shared.reserve_text(bytes, "reverse")?;
            filters::reverse(&value)
        }
        ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
            containers::reversed_items(&shared, &value)
        }
        _ => filters::reverse(&value),
    });
    let shared = Arc::clone(budget);
    environment.add_filter("lines", move |text: Arc<str>| -> Result<Value, Error> {
        shared.reserve_copies(text.lines().count(), 1, "lines")?;
        shared.reserve_text(text.len(), "lines")?;
        Ok(filters::lines(text))
    });
    let shared = Arc::clone(budget);
    environment.add_function(
        "dict",
        move |value: Option<Value>, update: Kwargs| -> Result<Value, Error> {
            let copied = value
                .as_ref()
                .filter(|value| value.kind() == ValueKind::Map)
                .and_then(Value::len)
                .unwrap_or(0);
            let entries = copied.saturating_add(update.args().count());
            shared.reserve_copies(entries, 2, "dict()")?;
            functions::dict(value, update)
        },
    );
    environment.remove_global("debug");
}

/// Charges a builtin that builds `values_per_item` values per item of `value`, before it runs.
///
/// Returns the value to hand to the builtin:
///
/// - unchanged when its length is known (a string counts its characters,
///   which is what MiniJinja iterates; a map counts its keys);
/// - for a lazy iterable of unknown length, its items collected into a list
///   within the sequence limit, which the builtin would have collected anyway
///   (this collection is charged as one value per item, on top of the
///   builtin's own charge);
/// - anything else unchanged and uncharged, for the builtin to handle or
///   reject exactly as MiniJinja does (`none`, undefined, numbers, ...).
fn charge_copy(
    budget: &RenderBudget,
    value: Value,
    values_per_item: usize,
    operation: &str,
) -> Result<Value, Error> {
    if let Some(items) = value.len() {
        budget.reserve_copies(items, values_per_item, operation)?;
        return Ok(value);
    }
    if value.kind() == ValueKind::Iterable {
        let items = collect_items(budget, [&value], operation)?;
        budget.reserve_copies(items.len(), values_per_item, operation)?;
        return Ok(Value::from(items));
    }
    Ok(value)
}

/// Upper bound of `text.replace(from, to)` (or `replacen` with `count`) in bytes.
///
/// See [`limits::replacement_bound`]; this measures the strings.
pub(crate) fn replaced_length(text: &str, from: &str, to: &str, count: Option<usize>) -> usize {
    limits::replacement_bound(
        text.len(),
        text.chars().count(),
        from.len(),
        to.len(),
        count,
    )
}

/// MiniJinja's `format` filter, stopped before its text exceeds the allowance.
///
/// A format may repeat a conversion with a key (`%(a)9999d%(a)9999d...`) as
/// often as it is long, so checking widths is not enough: every conversion is
/// formatted on its own, together with the text before it, after its value has
/// been printed within the budget and charged. The verified
/// [`formats::next_field`] finds the conversions where MiniJinja does. An
/// error comes from formatting the whole text once more; MiniJinja stops at
/// the conversion that failed here, so it builds no more than what fit.
fn bounded_format(
    budget: &RenderBudget,
    format: &str,
    arguments: Rest<Value>,
) -> Result<String, Error> {
    check_format_widths(budget, format)?;
    let bytes = format.as_bytes();
    let mut text = LimitedText::new(budget.text_allowance());
    let mut position = 0;
    let mut positional = arguments.iter();
    loop {
        let field = formats::next_field(bytes, position);
        let (operand, printed) = match field.map(|field| field.key) {
            // The text after the last conversion.
            None => (None, None),
            Some(None) => {
                let value = positional.next().cloned();
                (value.clone(), value)
            }
            // The filter looks a key up in its first argument.
            Some(Some((first, last))) => {
                let map = arguments.first().cloned();
                let value = map
                    .as_ref()
                    .and_then(|map| map.get_attr(&format[first..last]).ok());
                (map, value)
            }
        };
        if let Some(value) = printed.filter(|value| value.as_str().is_none()) {
            display_within(budget, &value, "format")?;
        }
        // A conversion without a letter is an error, as is a key without an end.
        let end = field.map_or(Some(format.len()), |field| field.end);
        let piece = end.and_then(|end| {
            filters::format(&format[position..end], Rest(operand.into_iter().collect())).ok()
        });
        let (Some(end), Some(piece)) = (end, piece) else {
            return filters::format(format, arguments);
        };
        if fmt::Write::write_str(&mut text, &piece).is_err() {
            return Err(printing_error(budget, "format", text.exceeded()));
        }
        position = end;
        if field.is_none() {
            break;
        }
    }
    let text = text.into_string();
    budget.reserve_text(text.len(), "format")?;
    Ok(text)
}

/// Rejects printf field widths or precisions in `format` above the text allowance.
///
/// MiniJinja's `format` pads a conversion such as `%999999999s` to its width
/// before any size check. The verified [`formats::next_field`] reads the
/// fields the way its printf parser reads them.
fn check_format_widths(budget: &RenderBudget, format: &str) -> Result<(), Error> {
    let allowance = budget.text_allowance();
    let mut position = 0;
    while let Some(field) = formats::next_field(format.as_bytes(), position) {
        for digits in [field.width, field.precision] {
            if formats::number(format.as_bytes(), digits) > allowance {
                return Err(limit_error(format!(
                    "format field width {} exceeds the {allowance} bytes this render may still produce",
                    &format[digits.0..digits.1]
                )));
            }
        }
        position = field.precision.1;
    }
    Ok(())
}

// Reference cycles through namespaces.

/// Every namespace a render creates, so their attributes can be cleared when it ends.
///
/// Namespaces are the only values a template can change, so they are the only
/// way it can build a reference cycle (`{% set ns.me = ns %}`, or two
/// namespaces that hold each other). Values are reference counted, so a cycle
/// outlives the render and leaks everything it reaches, at most one render
/// budget per render, but without bound across renders. MiniJinja clears
/// macro closures itself; this registry does the same for namespaces.
#[derive(Debug, Default)]
pub(crate) struct NamespaceRegistry {
    /// Namespaces created by the render's `namespace()` calls, in order.
    namespaces: Mutex<Vec<Value>>,
}

impl NamespaceRegistry {
    /// Records a namespace created by the render.
    fn record(&self, namespace: Value) {
        if let Ok(mut namespaces) = self.namespaces.lock() {
            namespaces.push(namespace);
        }
    }

    /// Plans the clearing of every recorded namespace without running it.
    #[cfg(test)]
    pub(crate) fn cleanup_plan(&self) -> CleanupPlan {
        match self.namespaces.lock() {
            Ok(namespaces) => CleanupPlan::for_namespaces(&namespaces),
            Err(_) => CleanupPlan::default(),
        }
    }

    /// Clears every attribute that can hold a reference, on every recorded namespace.
    ///
    /// See [`CleanupPlan`] for why this breaks every cycle and what it costs.
    /// Failures are ignored: this runs from a destructor, possibly while a
    /// panic unwinds.
    ///
    /// The namespaces are then released newest first. An attribute whose name
    /// is no identifier is not cleared, but it was given at creation and holds
    /// older values only, so every namespace it reaches is still registered:
    /// releasing one never frees another by native recursion.
    pub(crate) fn break_cycles(&self) {
        let mut namespaces = match self.namespaces.lock() {
            Ok(mut namespaces) => std::mem::take(&mut *namespaces),
            Err(_) => return,
        };
        CleanupPlan::for_namespaces(&namespaces).run();
        while namespaces.pop().is_some() {}
    }
}

/// The attribute assignments that break every reference cycle through a render's namespaces.
///
/// A cycle through a namespace needs an attribute assigned after the
/// namespace existed: lists and maps are immutable, and `namespace(defaults)`
/// can only refer to older values. `{% set ns.name = value %}` assigns only
/// identifier names, so setting every identifier-named attribute whose value
/// can hold a reference (a sequence, map, iterable, or object such as another
/// namespace or a macro) to `none` breaks every cycle. Undefined, `none`,
/// booleans, numbers, strings, and bytes hold no references and are left
/// alone.
///
/// Templates cannot assign attributes any other way, so the plan runs as a
/// generated template with one loop per attribute *name* over the namespaces
/// that hold it:
/// `{% for n in groups[0] %}{% set n.name = none %}{% endfor %}...`. Its work
/// is one assignment per `(namespace, attribute)` pair it clears, and every
/// such pair was created by an instruction of the render's fuel or charged to
/// its budget by `namespace(defaults)`; the generated source holds each
/// distinct name once. It runs with fuel proportional to that work, so even
/// a template that creates tens of thousands of namespaces and thousands of
/// attribute names costs only what it built.
#[derive(Debug, Default)]
pub(crate) struct CleanupPlan {
    /// For each attribute name, the namespaces whose attribute of that name must be cleared.
    groups: BTreeMap<String, Vec<Value>>,
    /// Total `(namespace, attribute)` pairs across all groups.
    assignments: usize,
}

impl CleanupPlan {
    /// Instructions of fuel granted per assignment and per group, with ample headroom.
    ///
    /// One loop iteration and its assignment take about six instructions and
    /// one loop about eight, so a quarter of the grant suffices; the fuel
    /// only stops a plan that is somehow far larger than its accounting.
    const FUEL_PER_STEP: u64 = 32;

    /// Groups the identifier-named, reference-holding attributes of `namespaces` by name.
    fn for_namespaces(namespaces: &[Value]) -> Self {
        let mut plan = Self::default();
        for namespace in namespaces {
            let Ok(keys) = namespace.try_iter() else {
                continue;
            };
            for key in keys {
                let Some(name) = key.as_str().filter(|name| is_identifier(name)) else {
                    continue;
                };
                let holds_references = namespace.get_attr(name).is_ok_and(|value| {
                    matches!(
                        value.kind(),
                        ValueKind::Seq | ValueKind::Map | ValueKind::Iterable | ValueKind::Plain
                    )
                });
                if holds_references {
                    plan.groups
                        .entry(name.to_owned())
                        .or_default()
                        .push(namespace.clone());
                    plan.assignments += 1;
                }
            }
        }
        plan
    }

    /// Number of `(namespace, attribute)` assignments the plan makes.
    #[cfg(test)]
    pub(crate) fn assignments(&self) -> usize {
        self.assignments
    }

    /// The distinct attribute names the plan clears, in order.
    #[cfg(test)]
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.groups.keys().map(String::as_str)
    }

    /// The generated template: one loop per name over `groups[i]`.
    pub(crate) fn source(&self) -> String {
        let mut source = String::new();
        for (index, name) in self.groups.keys().enumerate() {
            source.push_str(&format!(
                "{{% for n in groups[{index}] %}}{{% set n.{name} = none %}}{{% endfor %}}"
            ));
        }
        source
    }

    /// Fuel for the generated template: [`Self::FUEL_PER_STEP`] per assignment and per group.
    pub(crate) fn fuel(&self) -> u64 {
        limits::cleanup_fuel(self.assignments, self.groups.len(), Self::FUEL_PER_STEP)
    }

    /// Runs the assignments in a fresh, fuel-limited environment, ignoring failures.
    fn run(self) {
        if self.groups.is_empty() {
            return;
        }
        let source = self.source();
        let mut environment = Environment::new();
        environment.set_fuel(Some(self.fuel()));
        let groups = self
            .groups
            .into_values()
            .map(Value::from)
            .collect::<Vec<_>>();
        let _ = environment.render_str(&source, minijinja::context! { groups => groups });
    }
}

/// Whether `name` is an ASCII identifier MiniJinja's lexer reads as one name.
///
/// The verified [`scan::is_identifier`] on its bytes.
fn is_identifier(name: &str) -> bool {
    scan::is_identifier(name.as_bytes())
}

/// Clears a render's namespaces when dropped, including while a panic unwinds.
#[derive(Debug)]
pub(crate) struct CycleBreaker(
    /// Registry shared with the render's `namespace()` function; cleared on drop.
    pub(crate) Arc<NamespaceRegistry>,
);

impl Drop for CycleBreaker {
    /// Breaks every namespace cycle the render built.
    fn drop(&mut self) {
        self.0.break_cycles();
    }
}

/// Replaces `namespace()` with MiniJinja's own function plus registration and charging.
///
/// The registry keeps every namespace alive until the render ends, so each
/// one is charged to `budget` as one item plus one item and the key text per
/// attribute copied from `defaults` (a map or keyword arguments), before it
/// is built. A template that creates namespaces in a loop therefore stays
/// within the render's budget like any other production.
pub(crate) fn install_namespace_registry(
    environment: &mut Environment<'_>,
    registry: &Arc<NamespaceRegistry>,
    budget: &Arc<RenderBudget>,
) {
    let shared = Arc::clone(registry);
    let budget = Arc::clone(budget);
    environment.add_function(
        "namespace",
        move |defaults: Option<Value>| -> Result<Value, Error> {
            /// Operation name quoted by the namespace charge's limit errors.
            const OPERATION: &str = "namespace()";
            let (attributes, key_bytes) = match &defaults {
                // Other values are MiniJinja's error, reported by the call below.
                Some(map) if map.kind() == ValueKind::Map => {
                    map.try_iter()?
                        .fold((0usize, 0usize), |(count, bytes), key| {
                            let length = key.as_str().map_or(0, str::len);
                            (count.saturating_add(1), bytes.saturating_add(length))
                        })
                }
                _ => (0, 0),
            };
            budget.reserve_items(attributes.saturating_add(1), OPERATION)?;
            budget.reserve_text(key_bytes, OPERATION)?;
            let namespace = functions::namespace(defaults)?;
            shared.record(namespace.clone());
            Ok(namespace)
        },
    );
}

// Bounded rendered output.

/// An [`io::Write`] target for the rendered prompt that refuses to grow past the output limit.
///
/// MiniJinja streams output through it, so a template that prints too much
/// fails at the write that crosses the limit instead of after building the
/// whole prompt.
#[derive(Debug)]
pub(crate) struct BoundedOutput {
    /// Rendered UTF-8 bytes so far, never more than `limit`.
    bytes: Vec<u8>,
    /// Largest permitted length in bytes.
    limit: usize,
    /// Whether a write was refused.
    exceeded: bool,
}

impl BoundedOutput {
    /// An empty output that holds at most `limit` bytes.
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            exceeded: false,
        }
    }

    /// Whether a write was refused.
    pub(crate) fn exceeded(&self) -> bool {
        self.exceeded
    }

    /// The rendered prompt.
    ///
    /// MiniJinja writes only `str` data, so the bytes are UTF-8; invalid bytes
    /// would be reported rather than silently replaced.
    pub(crate) fn into_string(self) -> Result<String, Error> {
        String::from_utf8(self.bytes).map_err(|error| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("rendered chat template is not UTF-8: {error}"),
            )
        })
    }
}

impl io::Write for BoundedOutput {
    /// Appends `buffer` if it fits, else records the overflow and fails.
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if !limits::appended_within(self.bytes.len(), buffer.len(), self.limit) {
            self.exceeded = true;
            return Err(io::Error::other("rendered chat template output limit"));
        }
        self.bytes.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    /// Nothing is buffered.
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "sandbox_tests.rs"]
mod tests;
