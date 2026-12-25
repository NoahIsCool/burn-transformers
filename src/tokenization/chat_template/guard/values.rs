//! Where the values of a template go: the cells and flows its nesting analysis needs.
//!
//! The guard's parser reports every construct that moves a value, and
//! [`Values`] turns it into flows between cells (see [`flow`](super::flow)):
//! what a variable, namespace attribute, or argument can hold, and how much
//! deeper a filter or call nests its operands. The places that store a value
//! or descend into it are *sites*. [`Values::deep_sites`] solves the flows and
//! tells which sites may get a value past the nesting limit.
//!
//! # What nests
//!
//! | Construct | Depth of the result |
//! |---|---|
//! | string, number, comparison, `~`, arithmetic, macro call | 0 |
//! | `[a, b]`, `(a, b)`, `{k: v}` | the deepest part + 1 |
//! | `x.name`, `x[i]`, `x\|first`, an item of a loop over `x` | `x` - 1 |
//! | `x[a:b]`, `x\|sort`, `x\|select(...)`, ... | `x` |
//! | `a or b`, `a if c else b`, `a + b`, `x\|default(y)` | the deeper of the two |
//! | `x.items()`, `x\|batch(n)`, `x\|zip(y)` | the deepest operand + 1 |
//! | `x\|groupby(name)` | `x` + 2 |
//! | `namespace(...)` | the deepest attribute of any namespace + 1 |
//! | a loop's `loop` | what it iterates over + 1 |
//! | a macro used as a value | 2 |
//!
//! A filter or method that no value has ends the render, as does `dict(...)`
//! of a sum, which is never a map. Nothing of theirs needs a bound.
//!
//! # Variables
//!
//! A `for` loop, `with` block, macro, or `{% call %}` block has variables of
//! its own, which end with it. A read looks for the name there, then in the
//! scopes around, then in the template's context. There is one cell per scope
//! and name. Statements may run in any order as far as the analysis knows, so
//! the cell of a scope also takes whatever the scopes around it can hold under
//! that name, and the outermost one the context's values.
//!
//! A macro sees the variables around its declaration, wherever it is called.
//! A `{% block %}` that `self.name()` runs and a `recursive` loop that
//! `loop(...)` runs again see those of the calling place instead. In a
//! template with either, all variables of one name are one.
//!
//! # Namespaces
//!
//! A namespace is the one container a template can change, so its bound
//! covers everything any namespace ever holds. That would make every
//! `{% set ns.x = [ns.y] %}` look like a cycle, so an attribute that is read
//! as `ns.x`, from a variable the template assigns `namespace(...)` to, is
//! bounded by the values assigned to an attribute `x` only.
//!
//! # Calls
//!
//! Calls are matched by name: the arguments of `m(...)` reach the parameters
//! of the macros called `m`, by position or name. A macro returns text, and
//! the sandbox ends a render at ten calls inside each other, so an argument
//! that a macro hands on to itself, one level deeper each time, stays bounded
//! (see [`calls`](super::calls)). If the template uses a macro, `caller`, or
//! `loop` as a value, or keeps a call's keyword arguments as a map, any
//! argument may reach any parameter. If it uses `dict` or `namespace` as a
//! value, calls no longer show which of them build containers, and every site
//! gets a check. A name that a statement before in the same or an enclosing
//! body has assigned is no such use (see [`Values::variable`]).

use std::collections::{BTreeMap, BTreeSet};

use super::{
    super::{CHAT_TEMPLATE_RECURSION_LIMIT, sandbox},
    calls::{Scope, exceeds_in_calls, unroll},
    depth::Statement,
    flow::{Bound, CONTEXT_NESTING, FLAT, Flows, exceeds, inner, no_flows, wrapped},
};

/// Most macro calls the sandbox lets run inside each other.
///
/// MiniJinja counts four levels for a call and two for the variables it sees.
const NESTED_CALLS: usize = CHAT_TEMPLATE_RECURSION_LIMIT / 6;
/// Most flows that are copied for each of those calls, 4 MiB; with more, every deep place gets a check.
///
/// The published templates that need the copies have at most 1,487.
const UNROLLED_FLOWS: usize = 131_072;
/// Levels of a macro that is used as a value: a map with the list of its parameters.
const MACRO: usize = 2;
/// The functions that build containers.
const CONSTRUCTORS: [&str; 2] = ["dict", "namespace"];
/// Most levels `map('map', ..., 'groupby')` adds with the `map`s the sandbox lets nest.
///
/// The filter and each `map` it applies replace a list by a list or split a
/// string into its characters, one level at most. No last filter adds more
/// than two levels to a list or three to a string.
const NESTED_MAP: usize = sandbox::NESTED_MAPS + 4;

/// A variable: its name and the scope that assigns or reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Variable<'a> {
    /// The variable's name.
    name: &'a str,
    /// Number of the scope; the template itself has 0.
    scope: usize,
}

/// The body of an open statement, or the whole template.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Body<'a> {
    /// Number of its scope.
    scope: usize,
    /// Variables that hold an assigned value wherever the parser stands in this body.
    assigned: BTreeSet<&'a str>,
    /// Whether it can run without the statements around it, as a macro does.
    detached: bool,
}

/// The variable `caller`, which every macro has.
const CALLER: Variable<'static> = Variable {
    name: "caller",
    scope: 0,
};

/// What a cell stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place<'a> {
    /// Values assigned to a variable, loop target, or parameter, or passed in by the caller.
    Assigned(
        /// The variable.
        Variable<'a>,
    ),
    /// Values of a variable read on its own, a namespace included.
    Read(
        /// The variable.
        Variable<'a>,
    ),
    /// Values of `name.attribute`.
    Member(
        /// The variable.
        Variable<'a>,
        /// The attribute's name.
        &'a str,
    ),
    /// Values of `name[...]`.
    Members(
        /// The variable.
        Variable<'a>,
    ),
    /// Values of one attribute of every namespace.
    Attribute(
        /// The attribute's name.
        &'a str,
    ),
    /// Values of namespace attributes whose names only the running template knows.
    UnnamedAttribute,
    /// Values of every attribute of every namespace.
    AnyAttribute,
    /// One argument of the calls to one name.
    Argument(
        /// The name that is called.
        &'a str,
        /// Which argument.
        Slot<'a>,
    ),
    /// Arguments of every call that may reach any macro.
    AnyArguments,
    /// The `loop` objects.
    Loop,
}

/// Which argument of a call a cell stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Slot<'a> {
    /// The positional argument with this index.
    Position(usize),
    /// The keyword argument with this name.
    Named(&'a str),
    /// One from a splat, whose position or name only the running template knows.
    Any,
}

/// What a call calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Callee<'a> {
    /// `name(...)`: a macro, a global function, or a recursive loop.
    Function(
        /// The name that is called.
        &'a str,
    ),
    /// `value.name(...)`, or a value that is called.
    Method,
    /// `value|name(...)` or `value is name(...)`, which cannot reach a macro.
    Engine,
}

/// Bounds of the arguments of one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Arguments<'a> {
    /// The deepest positional argument.
    pub(super) positional: Bound,
    /// The deepest keyword argument, if there is any.
    pub(super) named: Option<Bound>,
    /// Index of the next positional argument; unknown after a `*splat`.
    pub(super) next: Option<usize>,
    /// Text between the quotes of the first argument, if that is a string literal.
    pub(super) literal: Option<&'a str>,
    /// Whether there is an argument `attribute=...`.
    pub(super) attribute: bool,
    /// Whether a positional argument is a sum, which is never a map.
    pub(super) sum: bool,
}

/// The arguments of a call without any.
pub(super) const NO_ARGUMENTS: Arguments<'static> = Arguments {
    positional: FLAT,
    named: None,
    next: Some(0),
    literal: None,
    attribute: false,
    sum: false,
};

/// The name of one argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Label<'a> {
    /// `value`.
    Positional,
    /// An item of `*values`.
    Item,
    /// `name=value`.
    Named(
        /// The argument's name.
        &'a str,
    ),
    /// An entry of `**mapping`.
    Entry,
}

/// The cells of one template, its flows, and the places that take a value.
#[derive(Debug)]
pub(super) struct Values<'a> {
    /// The constraints collected so far.
    flows: Flows,
    /// Cell of each place that was mentioned.
    cells: BTreeMap<Place<'a>, usize>,
    /// Variables the template assigns `namespace(...)` to.
    namespaces: BTreeSet<Variable<'a>>,
    /// Names of the template's macros, `caller` and `loop` included.
    macros: BTreeSet<&'a str>,
    /// Names whose value is used where it may be a macro or function of that name.
    used: BTreeSet<&'a str>,
    /// Whether a value may be a map of keyword arguments, which a macro reads as such again.
    keywords_kept: bool,
    /// For each scope, the one around it.
    scopes: Vec<usize>,
    /// The bodies around the tag being read, innermost last.
    bodies: Vec<Body<'a>>,
    /// Whether a body can run inside others than those it stands in.
    ///
    /// `self.name()` runs a `{% block %}` and `loop(...)` a recursive loop with
    /// the variables of the place that calls them.
    moving: bool,
    /// Most levels of a value that comes with the template's context.
    context: usize,
    /// Bound of the value at every place that may need a check, in source order.
    sites: Vec<Bound>,
    /// For each of those places, whether an earlier pass found that it needs one.
    deep: Vec<bool>,
}

impl<'a> Values<'a> {
    /// An empty analysis for one pass over a template.
    ///
    /// `deep` is the result of an earlier pass ([`Self::deep_sites`]), or
    /// empty in the first one.
    pub(super) fn new(deep: Vec<bool>) -> Self {
        Self {
            flows: no_flows(),
            cells: BTreeMap::new(),
            namespaces: BTreeSet::new(),
            macros: BTreeSet::from(["caller", "loop"]),
            used: BTreeSet::new(),
            keywords_kept: false,
            scopes: vec![0],
            bodies: vec![Body::default()],
            moving: false,
            context: CONTEXT_NESTING,
            sites: Vec::new(),
            deep,
        }
    }

    /// The cell of `place`, created on its first mention.
    fn cell(&mut self, place: Place<'a>) -> usize {
        if let Some(&cell) = self.cells.get(&place) {
            return cell;
        }
        let cell = self.flows.cell(match place {
            Place::Assigned(Variable { scope: 0, .. }) => self.context,
            _ => 0,
        });
        self.cells.insert(place, cell);
        cell
    }

    /// Bound of whatever `place` holds.
    fn held(&mut self, place: Place<'a>) -> Bound {
        Bound {
            cell: self.cell(place),
            less: 0,
            more: 0,
        }
    }

    /// Records that `value` can get into `place`.
    fn store(&mut self, value: Bound, place: Place<'a>) {
        let cell = self.cell(place);
        self.flows.flow(value, cell);
    }

    // Scopes.

    /// Records that the body of `statement` starts here.
    pub(super) fn open(&mut self, statement: Statement) {
        let around = self.scope();
        let scope = match statement {
            Statement::For | Statement::With | Statement::Macro | Statement::Call => {
                self.scopes.push(around);
                self.scopes.len() - 1
            }
            _ => around,
        };
        let block = matches!(statement, Statement::Block);
        self.moving |= block;
        if matches!(statement, Statement::Call) {
            self.store(levels(MACRO), Place::Assigned(CALLER));
        }
        self.enter(Body {
            scope,
            assigned: BTreeSet::new(),
            detached: block || matches!(statement, Statement::Macro | Statement::Call),
        });
    }

    /// Records that the parser stands in `body` again.
    pub(super) fn enter(&mut self, body: Body<'a>) {
        self.bodies.push(body);
    }

    /// Records the end of the innermost body and returns it.
    ///
    /// The template itself does not end, whatever the tags claim.
    pub(super) fn leave(&mut self) -> Body<'a> {
        if self.bodies.len() > 1 {
            self.bodies.pop().unwrap_or_default()
        } else {
            Body::default()
        }
    }

    /// Records an `elif` or `else`, whose body replaces the one before it.
    ///
    /// The one of a loop runs after the loop, without its variables.
    pub(super) fn alternative(&mut self) {
        self.leave();
        let scope = self.scope();
        self.enter(Body {
            scope,
            ..Body::default()
        });
    }

    /// Number of the scope the parser stands in.
    fn scope(&self) -> usize {
        self.bodies.last().map_or(0, |body| body.scope)
    }

    /// The variable `name` as the scope being read knows it.
    fn local(&self, name: &'a str) -> Variable<'a> {
        Variable {
            name,
            scope: self.scope(),
        }
    }

    /// Records that `name` holds an assigned value in the rest of the innermost body.
    pub(super) fn assigned(&mut self, name: &'a str) {
        if let Some(body) = self.bodies.last_mut() {
            body.assigned.insert(name);
        }
    }

    /// Whether `name` holds an assigned value at this place whenever the parser's body runs.
    ///
    /// A detached body can run before the assignments around it, or after the
    /// name has got another value.
    fn is_assigned(&self, name: &str) -> bool {
        for body in self.bodies.iter().rev() {
            if body.assigned.contains(name) {
                return true;
            }
            if body.detached {
                break;
            }
        }
        false
    }

    // Reading.

    /// Bound of a variable used on its own.
    ///
    /// It is a use of the macro or function of that name unless the template
    /// has assigned something else to it. MiniJinja assigns `caller` and
    /// `loop` itself.
    pub(super) fn variable(&mut self, name: &'a str) -> Bound {
        if ["caller", "loop"].contains(&name) || !self.is_assigned(name) {
            self.used.insert(name);
        }
        self.held(Place::Read(self.local(name)))
    }

    /// Bound of a variable one of whose methods is called.
    ///
    /// `loop.index()` does not hand the loop on, so it is no use of `loop` as a
    /// value (see [`Self::connect_calls`]).
    pub(super) fn receiver(&mut self, name: &'a str) -> Bound {
        if name == "loop" {
            let assigned = self.held(Place::Assigned(self.local(name)));
            let loops = self.held(Place::Loop);
            self.either(assigned, loops)
        } else {
            self.variable(name)
        }
    }

    /// Bound of `name.attribute`.
    pub(super) fn member(&mut self, name: &'a str, attribute: &'a str) -> Bound {
        self.held(Place::Member(self.local(name), attribute))
    }

    /// Bound of `name[...]`.
    pub(super) fn members(&mut self, name: &'a str) -> Bound {
        self.held(Place::Members(self.local(name)))
    }

    /// Bound of an expression that yields a value bounded by `left` or by `right`.
    pub(super) fn either(&mut self, left: Bound, right: Bound) -> Bound {
        self.flows.join(left, right)
    }

    /// Bound of the values a loop over `iterable` assigns to its target.
    pub(super) fn iterated(&mut self, iterable: Bound) -> Bound {
        self.store(wrapped(iterable, 1), Place::Loop);
        inner(iterable)
    }

    /// Bound of the values a `recursive` loop assigns to its target when `loop(...)` runs it again.
    pub(super) fn repeated(&mut self) -> Bound {
        self.moving = true;
        let argument = self.held(Place::Argument("loop", Slot::Position(0)));
        let splat = self.held(Place::Argument("loop", Slot::Any));
        let iterable = self.either(argument, splat);
        self.iterated(iterable)
    }

    // Assigning.

    /// Records `name = value` for a variable, loop target, or parameter.
    pub(super) fn assign(&mut self, name: &'a str, value: Bound) {
        self.store(value, Place::Assigned(self.local(name)));
    }

    /// Records `name = namespace(...)`, whose attributes are told apart by name.
    pub(super) fn assign_namespace(&mut self, name: &'a str) {
        self.namespaces.insert(self.local(name));
    }

    /// Whether the template assigns `namespace(...)` to `variable` in a scope it can see.
    fn is_namespace(&self, variable: Variable<'a>) -> bool {
        let Variable { name, mut scope } = variable;
        if self.moving {
            let last = Variable {
                name,
                scope: usize::MAX,
            };
            return self
                .namespaces
                .range(Variable { name, scope: 0 }..=last)
                .next()
                .is_some();
        }
        while !self.namespaces.contains(&Variable { name, scope }) {
            if scope == 0 {
                return false;
            }
            scope = self.scopes[scope];
        }
        true
    }

    /// Records `namespace.attribute = value`.
    pub(super) fn assign_attribute(&mut self, attribute: &'a str, value: Bound) {
        self.store(value, Place::Attribute(attribute));
    }

    /// Records a macro called `name`.
    pub(super) fn define(&mut self, name: &'a str) {
        self.macros.insert(name);
        self.assign(name, levels(MACRO));
        // In a loop, the variable may hold this macro at an earlier place.
        if self.bodies.iter().any(|body| body.assigned.contains(name)) {
            self.used.insert(name);
        }
    }

    /// Records that the macro `name` calls its argument number `index` `parameter`.
    pub(super) fn parameter(&mut self, name: &'a str, index: usize, parameter: &'a str) {
        for slot in [Slot::Position(index), Slot::Named(parameter), Slot::Any] {
            let argument = self.held(Place::Argument(name, slot));
            self.assign(parameter, argument);
        }
    }

    // Calling.

    /// Adds one argument, `value`, to the `arguments` of a call of `callee`.
    pub(super) fn pass(
        &mut self,
        callee: Callee<'a>,
        label: Label<'a>,
        value: Bound,
        arguments: &mut Arguments<'a>,
    ) {
        let slot = match (label, arguments.next) {
            (Label::Positional, Some(index)) => {
                arguments.next = Some(index + 1);
                Slot::Position(index)
            }
            (Label::Named(name), _) => Slot::Named(name),
            (Label::Positional | Label::Item | Label::Entry, _) => Slot::Any,
        };
        if matches!(label, Label::Positional | Label::Item) {
            arguments.positional = self.either(arguments.positional, value);
            arguments.next = arguments.next.filter(|_| label == Label::Positional);
        } else {
            arguments.attribute |= label == Label::Named("attribute");
            arguments.named = Some(match arguments.named {
                Some(others) => self.either(others, value),
                None => value,
            });
        }
        match callee {
            Callee::Function(name) => {
                self.store(value, Place::Argument(name, slot));
                if name == "namespace" {
                    match label {
                        Label::Positional | Label::Item => {
                            self.store(inner(value), Place::UnnamedAttribute);
                        }
                        Label::Named(attribute) => self.assign_attribute(attribute, value),
                        Label::Entry => self.store(value, Place::UnnamedAttribute),
                    }
                }
                // The block of a `{% call %}` arrives as this argument, in whatever macro.
                if label == Label::Named("caller") {
                    self.store(value, Place::Assigned(CALLER));
                }
            }
            Callee::Method => self.store(value, Place::AnyArguments),
            Callee::Engine => {}
        }
    }

    /// Bound of any one argument of a function that knows its keywords.
    fn given(&mut self, arguments: Arguments<'a>) -> Bound {
        match arguments.named {
            Some(named) => self.either(arguments.positional, named),
            None => arguments.positional,
        }
    }

    /// Bound of any one argument of a function that takes whatever comes.
    ///
    /// It gets the keyword arguments as a map at the end of the others, and
    /// may return that map.
    fn listed(&mut self, arguments: Arguments<'a>) -> Bound {
        match arguments.named {
            Some(named) => {
                self.keywords_kept = true;
                self.either(arguments.positional, wrapped(named, 1))
            }
            None => arguments.positional,
        }
    }

    /// Bound of `name(...)`.
    pub(super) fn call(&mut self, name: &str, arguments: Arguments<'a>) -> Bound {
        match name {
            "namespace" => {
                let attributes = self.held(Place::AnyAttribute);
                wrapped(attributes, 1)
            }
            // A copy of a map, with the keyword arguments as more entries.
            // Anything but a map ends the render.
            "dict" => {
                let copied = if arguments.sum {
                    FLAT
                } else {
                    arguments.positional
                };
                let entries = wrapped(arguments.named.unwrap_or(FLAT), 1);
                self.either(copied, entries)
            }
            _ => returned(),
        }
    }

    /// Bound of `receiver.name(...)`.
    ///
    /// With a name that no method has, either the render ends here, or it is
    /// an attribute that holds a macro or function, which is called.
    pub(super) fn method(
        &mut self,
        name: &str,
        receiver: Bound,
        arguments: Arguments<'a>,
    ) -> Bound {
        self.known_method(name, receiver, arguments)
            .unwrap_or_else(returned)
    }

    /// Bound of what the method `name` returns, or `None` if no value has such a method.
    fn known_method(
        &mut self,
        name: &str,
        receiver: Bound,
        arguments: Arguments<'a>,
    ) -> Option<Bound> {
        Some(match name {
            "items" => wrapped(receiver, 1),
            "keys" | "values" => receiver,
            "get" => {
                let given = self.listed(arguments);
                self.either(inner(receiver), given)
            }
            "rsplit" | "split" | "splitlines" => levels(1),
            "capitalize" | "count" | "endswith" | "find" | "index" | "isalnum" | "isalpha"
            | "isdecimal" | "isdigit" | "islower" | "isnumeric" | "isspace" | "isupper"
            | "join" | "lower" | "lstrip" | "removeprefix" | "removesuffix" | "replace"
            | "rfind" | "rindex" | "rstrip" | "startswith" | "strip" | "swapcase" | "title"
            | "upper" => FLAT,
            // The methods of `loop`, whatever holds it.
            "cycle" => self.listed(arguments),
            "changed" => {
                // The loop keeps the list of arguments for the next call.
                let given = self.listed(arguments);
                self.store(wrapped(given, 2), Place::Loop);
                FLAT
            }
            _ => return None,
        })
    }

    /// Bound of `operand|name(...)`.
    ///
    /// The render ends at a name that no filter has.
    pub(super) fn filter(&mut self, name: &str, operand: Bound, arguments: Arguments<'a>) -> Bound {
        self.known_filter(name, operand, arguments).unwrap_or(FLAT)
    }

    /// Bound of what the filter `name` returns, or `None` if there is no such filter.
    fn known_filter(
        &mut self,
        name: &str,
        operand: Bound,
        arguments: Arguments<'a>,
    ) -> Option<Bound> {
        Some(match name {
            "abs"
            | "bool"
            | "capitalize"
            | "count"
            | "e"
            | "escape"
            | "float"
            | "format"
            | "indent"
            | "int"
            | "join"
            | "length"
            | "lower"
            | "pprint"
            | "replace"
            | "round"
            | "safe"
            | "string"
            | "sum"
            | "title"
            | "tojson"
            | "trim"
            | "upper"
            | sandbox::CONCAT_FILTER => FLAT,
            "lines" | "split" => levels(1),
            sandbox::NESTING_FILTER
            | sandbox::OPERAND_FILTER
            | sandbox::SLICE_FILTER
            | sandbox::SPLAT_FILTER => operand,
            "attr" | "first" | "last" | "max" | "min" => inner(operand),
            "d" | "default" | sandbox::ADD_FILTER | sandbox::MULTIPLY_FILTER => {
                let given = self.listed(arguments);
                self.either(operand, given)
            }
            "list" | "reject" | "rejectattr" | "reverse" | "select" | "selectattr" | "sort"
            | "unique" => self.sequence(operand),
            "dictsort" | "items" => {
                let entries = self.sequence(operand);
                wrapped(entries, 1)
            }
            "chain" => {
                let given = self.listed(arguments);
                let parts = self.either(operand, given);
                self.sequence(parts)
            }
            "zip" => {
                let given = self.listed(arguments);
                let columns = self.either(operand, given);
                let columns = self.sequence(columns);
                wrapped(columns, 1)
            }
            "batch" | "slice" => {
                // The fill value stands inside a row, as the items do.
                let given = self.listed(arguments);
                let rows = self.either(operand, wrapped(given, 1));
                let rows = self.sequence(rows);
                wrapped(rows, 1)
            }
            "groupby" => {
                // `(key, items)` pairs; a missing key is the argument `default`.
                let given = self.given(arguments);
                let groups = self.either(operand, given);
                let groups = self.sequence(groups);
                wrapped(groups, 2)
            }
            "map" if arguments.attribute => {
                let given = self.given(arguments);
                let found = self.either(inner(operand), given);
                wrapped(found, 1)
            }
            "map" => match arguments.literal.filter(|&name| name != "map") {
                Some(name) => {
                    let mapped = self.filter(
                        name,
                        inner(operand),
                        Arguments {
                            literal: None,
                            ..arguments
                        },
                    );
                    wrapped(mapped, 1)
                }
                None => {
                    let given = self.listed(arguments);
                    let deepest = self.either(operand, given);
                    wrapped(deepest, NESTED_MAP)
                }
            },
            _ => return None,
        })
    }

    /// Bound of `value` as a list, which a string becomes one of its characters.
    fn sequence(&mut self, value: Bound) -> Bound {
        self.either(value, levels(1))
    }

    // Checking.

    /// Records a place that takes `value` and returns whether an earlier pass found it too deep.
    pub(super) fn site(&mut self, value: Bound) -> bool {
        let index = self.sites.len();
        self.sites.push(value);
        self.deep.get(index).copied().unwrap_or(false)
    }

    /// Whether each place, in order, may take a value past the nesting limit; empty if none may.
    pub(super) fn deep_sites(mut self) -> Vec<bool> {
        if self.hides_constructors() {
            return vec![true; self.sites.len()];
        }
        let entangled = self.connect();
        let depths = self.flows.solve();
        let mut deep = self
            .sites
            .iter()
            .map(|&site| exceeds(site, &depths))
            .collect::<Vec<_>>();
        if deep.contains(&true) && !entangled {
            self.bound_by_calls(&mut deep);
        }
        if deep.contains(&true) {
            deep
        } else {
            Vec::new()
        }
    }

    /// Whether a call of `dict` or `namespace` may not show their name.
    ///
    /// The template may have used one as a value, or run a loop inside a macro
    /// that was given the loop, where assignments around the loop do not hold.
    fn hides_constructors(&self) -> bool {
        CONSTRUCTORS.iter().any(|name| self.used.contains(name))
            || (self.moving && self.used.contains("loop"))
    }

    /// Clears the places in `deep` whose value only grows from one macro call to the next one inside it.
    ///
    /// The sandbox ends a render at [`NESTED_CALLS`] nested calls, so such a
    /// value stays bounded (see [`calls`](super::calls)).
    fn bound_by_calls(&self, deep: &mut [bool]) {
        let scopes = self.call_scopes();
        let copies = self.flows.recorded().len() * (NESTED_CALLS + 1);
        if !scopes.contains(&Scope::Argument) || copies > UNROLLED_FLOWS {
            return;
        }
        let Some(unrolled) = unroll(&self.flows, &scopes, NESTED_CALLS) else {
            return;
        };
        let depths = unrolled.solve();
        for (deep, &site) in deep.iter_mut().zip(&self.sites) {
            *deep = *deep && exceeds_in_calls(site, &scopes, NESTED_CALLS, &depths);
        }
    }

    /// Who reads each cell when macros call each other.
    fn call_scopes(&self) -> Vec<Scope> {
        let mut scopes = vec![Scope::Local; self.flows.cells()];
        for (place, &cell) in &self.cells {
            scopes[cell] = match *place {
                Place::Assigned(_) => Scope::Variable,
                Place::Attribute(_)
                | Place::UnnamedAttribute
                | Place::AnyAttribute
                | Place::Loop => Scope::Shared,
                // A recursive loop runs in the call that started it.
                Place::Argument(name, _) if name != "loop" => Scope::Argument,
                _ => Scope::Local,
            };
        }
        scopes
    }

    /// Adds the flows that only the whole template shows.
    ///
    /// Returns whether it hides which argument reaches which parameter.
    fn connect(&mut self) -> bool {
        self.connect_variables();
        self.connect_namespaces();
        self.connect_loops();
        self.connect_calls()
    }

    /// Every mentioned place.
    fn places(&self) -> Vec<Place<'a>> {
        self.cells.keys().copied().collect()
    }

    /// Lets every read of a variable, and every scope that assigns one, see what the scopes around it assign.
    ///
    /// If bodies can run elsewhere, all variables of one name are one.
    fn connect_variables(&mut self) {
        for place in self.places() {
            match place {
                Place::Assigned(Variable { scope: 0, .. }) => {}
                Place::Assigned(Variable { name, .. }) if self.moving => {
                    let assigned = self.held(place);
                    self.store(assigned, Place::Assigned(Variable { name, scope: 0 }));
                }
                Place::Assigned(Variable { name, scope }) => {
                    let outside = self.visible(name, self.scopes[scope]);
                    self.store(outside, place);
                }
                Place::Read(Variable { name, scope }) => {
                    let value = self.visible(name, scope);
                    self.store(value, place);
                }
                Place::Member(Variable { name, scope }, _)
                | Place::Members(Variable { name, scope }) => {
                    let value = self.visible(name, scope);
                    self.store(inner(value), place);
                }
                _ => {}
            }
        }
    }

    /// Bound of what the nearest scope from `scope` outwards that assigns `name` lets it hold.
    fn visible(&mut self, name: &'a str, scope: usize) -> Bound {
        let mut scope = if self.moving { 0 } else { scope };
        while scope > 0
            && !self
                .cells
                .contains_key(&Place::Assigned(Variable { name, scope }))
        {
            scope = self.scopes[scope];
        }
        self.held(Place::Assigned(Variable { name, scope }))
    }

    /// Adds what namespaces hold to the reads that may read one.
    fn connect_namespaces(&mut self) {
        let any = self.held(Place::AnyAttribute);
        let unnamed = self.held(Place::UnnamedAttribute);
        self.store(unnamed, Place::AnyAttribute);
        for place in self.places() {
            match place {
                Place::Attribute(_) => {
                    let values = self.held(place);
                    self.store(values, Place::AnyAttribute);
                }
                Place::Read(variable) if self.is_namespace(variable) => {
                    self.store(wrapped(any, 1), place);
                }
                Place::Members(variable) if self.is_namespace(variable) => self.store(any, place),
                Place::Member(variable, attribute) if self.is_namespace(variable) => {
                    self.store(unnamed, place);
                    // An attribute nobody assigns by name has no cell yet, and needs none.
                    if self.cells.contains_key(&Place::Attribute(attribute)) {
                        let values = self.held(Place::Attribute(attribute));
                        self.store(values, place);
                    }
                }
                _ => {}
            }
        }
    }

    /// Adds the loops' own values to the reads of `loop`.
    ///
    /// Only `loop.previtem` and `loop.nextitem`, items of what is iterated,
    /// are not numbers.
    fn connect_loops(&mut self) {
        let loops = self.held(Place::Loop);
        for place in self.places() {
            match place {
                Place::Read(Variable { name: "loop", .. }) => self.store(loops, place),
                Place::Members(Variable { name: "loop", .. })
                | Place::Member(Variable { name: "loop", .. }, "nextitem" | "previtem") => {
                    self.store(inner(inner(loops)), place);
                }
                _ => {}
            }
        }
    }

    /// Lets every argument reach every parameter if the template hides which one it reaches.
    ///
    /// Returns whether it does: by using a macro as a value, or by keeping
    /// keyword arguments as a map.
    fn connect_calls(&mut self) -> bool {
        if !self.keywords_kept && self.macros.is_disjoint(&self.used) {
            return false;
        }
        let any = self.held(Place::AnyArguments);
        for place in self.places() {
            if let Place::Argument(..) = place {
                let given = self.held(place);
                self.store(given, Place::AnyArguments);
                self.store(any, place);
            }
        }
        true
    }
}

/// Bound of a value of at most `levels` levels that holds nothing of the template's.
fn levels(levels: usize) -> Bound {
    wrapped(FLAT, levels)
}

/// Bound of the result of a call, unless it is known to call `dict` or `namespace`.
///
/// Macros, `caller`, and `loop` return text, and `range` is a list of numbers.
/// A template that may call a constructor by another name is checked
/// everywhere (see [`Values::deep_sites`]).
pub(super) fn returned() -> Bound {
    levels(1)
}

#[cfg(test)]
#[path = "values_tests.rs"]
mod tests;
